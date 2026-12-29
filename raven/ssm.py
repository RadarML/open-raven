"""Selective state-space (Mamba) block.

RAVEN uses the Mamba block [1] in two places: one tiny block per receive
channel along fast time, and one wide block along the chirp (slow-time) axis.
This module is a single, dependency-free PyTorch implementation covering both:

* ``groups`` independent blocks are evaluated in parallel from batched
  parameters. This is how the per-RX encoders run without a Python loop over
  antennas; ``groups=1`` is an ordinary Mamba block.
* ``forward`` consumes whole sequences (training, full-frame inference),
  optionally continuing from a recurrent state; ``step`` advances one token.
  All three paths compute the same function, which is what makes chirp-wise
  streaming and early exit possible.

For an input token ``u_t`` (``d`` = ``d_model``, ``E = expand * d``,
``N = d_state``, ``R = dt_rank``) a block computes::

    [x_t, z_t]      = W_in u_t                                x, z in R^E
    x_t             = SiLU(causal depthwise conv_{d_conv}(x)_t)
    [r_t, B_t, C_t] = W_x x_t                                 r in R^R; B, C in R^N
    dt_t            = softplus(W_dt r_t + b_dt)               in R^E
    h_t             = exp(dt_t A) * h_{t-1} + (dt_t x_t) B_t  h in R^{E x N}, A = -exp(A_log)
    y_t             = h_t C_t + D * x_t
    out_t           = W_out (y_t * SiLU(z_t))

Parameterisation, defaults (``d_state=16``, ``d_conv=4``, ``expand=2``,
``dt_rank=ceil(d/16)``) and initialisation follow the reference implementation
``mamba_ssm.Mamba`` (v1). The reference package is not a dependency because
its CUDA kernels need a compiler toolchain; `tests/test_raven.py` checks this
implementation against it whenever it happens to be installed.

[1] Gu and Dao, "Mamba: Linear-Time Sequence Modeling with Selective State
    Spaces", arXiv:2312.00752.
"""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class MambaState(NamedTuple):
    """Recurrent state of a `Mamba` block after some prefix of a sequence.

    Attributes:
        conv: last ``d_conv - 1`` inputs of the causal convolution,
            ``(batch, groups, d_inner, d_conv - 1)``, oldest first.
        ssm: hidden state ``h`` of the selective SSM,
            ``(batch, groups, d_inner, d_state)``.
    """

    conv: Tensor
    ssm: Tensor


def selective_scan(
    decay: Tensor, drive: Tensor, readout: Tensor, h0: Tensor
) -> tuple[Tensor, Tensor]:
    """Run the linear recurrence ``h_t = decay_t * h_{t-1} + drive_t``.

    The loop is sequential in time and vectorised over everything else, which
    keeps it exact and makes its streaming equivalence trivial to verify.

    Args:
        decay: ``exp(dt_t A)``, shape ``(time, ..., d_inner, d_state)``.
        drive: ``(dt_t x_t) B_t``, same shape as `decay`.
        readout: ``C_t``, shape ``(time, ..., d_state)``.
        h0: initial state, shape ``(..., d_inner, d_state)``.

    Returns:
        ``(h_t C_t)`` for every step, shape ``(time, ..., d_inner)``, and the
        final state.
    """
    h = h0
    out = []
    for decay_t, drive_t, readout_t in zip(decay, drive, readout.unsqueeze(-1), strict=True):
        h = torch.addcmul(drive_t, decay_t, h)
        out.append(torch.matmul(h, readout_t).squeeze(-1))
    return torch.stack(out), h


class Mamba(nn.Module):
    """``groups`` independent Mamba blocks evaluated in parallel.

    Args:
        d_model: token dimension ``d`` (input and output).
        groups: number of independent blocks ``G``; block ``g`` only ever sees
            ``x[:, g]``.
        d_state: SSM state dimension ``N`` per inner channel.
        d_conv: kernel size of the causal depthwise convolution.
        expand: inner expansion factor (``d_inner = expand * d_model``).
        dt_rank: rank of the step-size projection; ``None`` selects
            ``ceil(d_model / 16)``.
        dt_min: lower end of the step-size range targeted at initialisation.
        dt_max: upper end of the step-size range targeted at initialisation.
        dt_init_floor: smallest step size allowed at initialisation.
    """

    def __init__(
        self,
        d_model: int,
        groups: int = 1,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        dt_init_floor: float = 1e-4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.groups = groups
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank is None else dt_rank
        g, e, n, r = groups, self.d_inner, d_state, self.dt_rank

        # Leading dimension of every parameter indexes the group.
        self.in_proj = nn.Parameter(torch.empty(g, 2 * e, d_model))
        self.conv_weight = nn.Parameter(torch.empty(g * e, 1, d_conv))
        self.conv_bias = nn.Parameter(torch.empty(g * e))
        self.x_proj = nn.Parameter(torch.empty(g, r + 2 * n, e))
        self.dt_proj_weight = nn.Parameter(torch.empty(g, e, r))
        self.dt_proj_bias = nn.Parameter(torch.empty(g, e))
        self.A_log = nn.Parameter(torch.empty(g, e, n))
        self.D = nn.Parameter(torch.empty(g, e))
        self.out_proj = nn.Parameter(torch.empty(g, d_model, e))
        self._reset_parameters(dt_min, dt_max, dt_init_floor)

    @torch.no_grad()
    def _reset_parameters(self, dt_min: float, dt_max: float, dt_init_floor: float) -> None:
        """Initialise as `mamba_ssm.Mamba` does (independently per group)."""

        def linear_(weight: Tensor, fan_in: int) -> None:
            # Default `nn.Linear` / `nn.Conv1d` initialisation.
            weight.uniform_(-1.0 / math.sqrt(fan_in), 1.0 / math.sqrt(fan_in))

        linear_(self.in_proj, self.d_model)
        linear_(self.conv_weight, self.d_conv)
        linear_(self.conv_bias, self.d_conv)
        linear_(self.x_proj, self.d_inner)
        linear_(self.out_proj, self.d_inner)
        linear_(self.dt_proj_weight, self.dt_rank)
        # Bias such that softplus(bias) is log-uniform in [dt_min, dt_max].
        dt = torch.exp(
            torch.rand_like(self.dt_proj_bias) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp_(min=dt_init_floor)
        self.dt_proj_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        # Real, negative poles -1, ..., -N for every inner channel.
        self.A_log.copy_(torch.log(torch.arange(1, self.d_state + 1, dtype=torch.float32)))
        self.D.fill_(1.0)

    def init_state(
        self, batch: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> MambaState:
        """State before any token has been seen (all zeros)."""
        device = self.A_log.device if device is None else device
        dtype = self.A_log.dtype if dtype is None else dtype
        shape = (batch, self.groups, self.d_inner)
        return MambaState(
            conv=torch.zeros(*shape, self.d_conv - 1, device=device, dtype=dtype),
            ssm=torch.zeros(*shape, self.d_state, device=device, dtype=dtype),
        )

    def _selection(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Input-dependent ``(dt, B, C)`` from the convolved features.

        Args:
            x: ``(batch, groups, ..., d_inner)``.

        Returns:
            ``dt`` with the shape of `x`, and ``B``, ``C`` with ``d_state``
            in place of ``d_inner``.
        """
        proj = torch.einsum("bg...e,gpe->bg...p", x, self.x_proj)
        rank, b, c = proj.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        bias = self.dt_proj_bias.view(1, self.groups, *([1] * (x.dim() - 3)), self.d_inner)
        dt = F.softplus(torch.einsum("bg...r,ger->bg...e", rank, self.dt_proj_weight) + bias)
        return dt, b, c

    def forward(
        self, x: Tensor, state: MambaState | None = None, return_state: bool = False
    ) -> Tensor | tuple[Tensor, MambaState]:
        """Process a sequence.

        Args:
            x: tokens, ``(batch, groups, length, d_model)``; a 3-D tensor
                ``(batch, length, d_model)`` is accepted when ``groups == 1``.
            state: state to continue from; ``None`` starts a new sequence.
            return_state: also return the state after the last token.

        Returns:
            Output tokens with the shape of `x`, and the final state if
            `return_state` is set.
        """
        squeeze = x.dim() == 3
        if squeeze:
            x = x.unsqueeze(1)
        batch, groups, length, _ = x.shape
        if groups != self.groups:
            raise ValueError(f"expected {self.groups} groups, got input of shape {tuple(x.shape)}")
        if state is None:
            state = self.init_state(batch, x.device, x.dtype)

        x, z = torch.einsum("bgld,ged->bgle", x, self.in_proj).chunk(2, dim=-1)

        # Causal depthwise convolution; the state supplies the left context.
        x = x.permute(0, 1, 3, 2)  # (batch, groups, d_inner, length)
        x = torch.cat([state.conv, x], dim=-1)
        conv_state = x[..., x.shape[-1] - (self.d_conv - 1) :]
        x = F.conv1d(
            x.reshape(batch, groups * self.d_inner, -1),
            self.conv_weight,
            self.conv_bias,
            groups=groups * self.d_inner,
        )
        x = F.silu(x).view(batch, groups, self.d_inner, length).transpose(2, 3)

        # Selective SSM. The scan runs time-major, (length, batch, groups, ...),
        # so that each step reads one contiguous slice.
        dt, b, c = self._selection(x)
        x, dt, b, c = (t.permute(2, 0, 1, 3) for t in (x, dt, b, c))
        decay = torch.exp(dt.unsqueeze(-1) * -torch.exp(self.A_log))
        drive = (dt * x).unsqueeze(-1) * b.unsqueeze(-2)
        y, ssm_state = selective_scan(decay, drive, c, state.ssm)
        y = (y + self.D * x).permute(1, 2, 0, 3) * F.silu(z)

        out = torch.einsum("bgle,gde->bgld", y, self.out_proj)
        if squeeze:
            out = out.squeeze(1)
        return (out, MambaState(conv_state, ssm_state)) if return_state else out

    def step(self, x: Tensor, state: MambaState) -> tuple[Tensor, MambaState]:
        """Advance by one token.

        Args:
            x: token, ``(batch, groups, d_model)``.
            state: state after the preceding tokens.

        Returns:
            Output token ``(batch, groups, d_model)`` and the updated state.
        """
        x, z = torch.einsum("bgd,ged->bge", x, self.in_proj).chunk(2, dim=-1)
        window = torch.cat([state.conv, x.unsqueeze(-1)], dim=-1)
        kernel = self.conv_weight.view(self.groups, self.d_inner, self.d_conv)
        x = F.silu((window * kernel).sum(-1) + self.conv_bias.view(self.groups, self.d_inner))

        dt, b, c = self._selection(x)
        decay = torch.exp(dt.unsqueeze(-1) * -torch.exp(self.A_log))
        h = decay * state.ssm + (dt * x).unsqueeze(-1) * b.unsqueeze(-2)
        y = torch.matmul(h, c.unsqueeze(-1)).squeeze(-1) + self.D * x
        out = torch.einsum("bge,gde->bgd", y * F.silu(z), self.out_proj)
        return out, MambaState(window[..., 1:], h)

    def macs(self) -> int:
        """Multiply-accumulates per token, summed over the groups.

        Counts every multiplication of the recurrence above: the four
        projections, the convolution, the discretisation ``exp(dt A)`` and
        ``(dt x) B``, the state update, the read-out ``h C + D x`` and the
        output gate. Activations are not counted.
        """
        d, e, n, r = self.d_model, self.d_inner, self.d_state, self.dt_rank
        projections = 2 * e * d + e * (r + 2 * n) + e * r + d * e
        conv = e * self.d_conv
        recurrence = e * n + (e + e * n) + e * n + (e * n + e) + e
        return self.groups * (projections + conv + recurrence)
