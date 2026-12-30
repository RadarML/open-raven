"""RAVEN: Radar Adaptive Vision Encoders (Sen, Mohammad, Mukhopadhyay; CVPR 2026).

Raw FMCW radar ADC samples are turned into BEV detection and free-space maps
in five stages (paper Sec. 3.2):

==================  ==========================  ===================================
`ChannelEncoder`    per-RX fast-time SSMs       (N_c, N_rx, N_s, 2) -> (N_c, N_rx, 2)
`AntennaMixer`      cross-antenna attention     (N_c, N_rx, 2)      -> (N_c, C)
`ChirpEncoder`      chirp-wise slow-time SSM    (N_c, C)            -> (N_c, D)
`GridDecoder`       projection to T x H x W     (L, D)              -> (channels, H', W')
                    and a shallow CNN (one
                    decoder per task)
==================  ==========================  ===================================

`Raven` ties the stages together and implements the sub-frame decision
framework (paper Sec. 3.3): decoding from chirp prefixes for multi-prefix
supervision, and the latent-novelty early-exit rule. As an NRDK model it takes
a batch of `raven.tasks.Frame` and returns `raven.tasks.Maps`.

Everything up to and including the chirp encoder is causal along the chirp
axis: the latent of chirp ``k`` depends on chirps ``1..k`` only. That property
is what lets a prefix of the latents be decoded as if the frame had ended
there, and it is asserted in `tests/test_raven.py`.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .ssm import Mamba, MambaState
from .tasks import Frame, Maps, _tuples


@dataclass(frozen=True)
class RavenConfig:
    """Architecture hyper-parameters.

    The defaults are the paper's RADIal model. Values the paper states are
    marked (paper); the others were inferred from its per-block parameter and
    MAC counts or chosen by us, and are discussed in the README.

    Attributes:
        n_rx: receive channels ``N_rx``, each with its own fast-time SSM. For
            TDM-MIMO radars these are the TX-RX virtual channels, as the
            paper does for RaDICaL.
        n_tx: number of learnable TX queries ``N_tx`` in the mixer.
        n_samples: fast-time samples per chirp ``N_s`` (complexity accounting
            only; the model accepts any length).
        n_chirps: chirps per frame ``N_c``.
        rx_tokens: tokens ``K`` kept per RX and chirp after fast-time pooling
            (paper: 1; ablated up to 16).
        mixer_dim: mixer token width ``d`` (paper: 64).
        mixer_heads: attention heads (paper: 8).
        mixer_ffn_mult: FFN expansion (paper: 4).
        chirp_token_dim: width ``C`` of the per-chirp token handed to the chirp
            encoder (inferred: 32); ``None`` hands over the ``2 N_rx N_tx``
            pair features directly, which is the literal reading of the
            paper's ``W_red``.
        d_model: chirp-encoder width ``D`` (inferred: 256).
        d_state: SSM state dimension of every SSM (paper: 16).
        d_conv: SSM convolution kernel (paper: 4).
        expand: SSM expansion (paper: 2).
        grid: spatial feature grid ``(H, W)`` (paper: 32 x 56).
        pool_bins: chirp-axis pooling length ``T`` (inferred: 8).
        decoder_channels: widths of the two decoder convolutions (ours).
        det_shape: detection map ``(H', W')``.
        seg_shape: segmentation map ``(H'', W'')``.
        prefixes: chirp-prefix lengths supervised during training; the last
            one must be the full frame.
        exit_block: block length ``K`` of the early-exit rule (inferred: 32).
        exit_threshold: novelty threshold ``tau`` (paper: 0.2).
        input_norm: how raw samples are brought to unit scale (ours; the paper
            does not say). ``"chirp"`` divides every chirp by its own RMS over
            all receivers and samples; ``"global"`` divides every receiver by
            one RMS measured on training data (`Raven.calibrate`).
        front_end: what the receiver SSMs see. ``"channels"`` (the paper):
            the receive channels as they are. ``"beams"`` (ours, a TDM
            variant): channels first combined into beams by `Beamformer`.
    """

    n_rx: int = 16
    n_tx: int = 12
    n_samples: int = 512
    n_chirps: int = 256
    rx_tokens: int = 1
    mixer_dim: int = 64
    mixer_heads: int = 8
    mixer_ffn_mult: int = 4
    chirp_token_dim: int | None = 32
    d_model: int = 256
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    grid: tuple[int, int] = (32, 56)
    pool_bins: int = 8
    decoder_channels: tuple[int, int] = (16, 8)
    det_shape: tuple[int, int] = (128, 224)
    seg_shape: tuple[int, int] = (256, 224)
    prefixes: tuple[int, ...] = (32, 64, 96, 128, 160, 192, 224, 256)
    exit_block: int = 32
    exit_threshold: float = 0.2
    input_norm: str = "chirp"
    front_end: str = "channels"

    def __post_init__(self) -> None:
        _tuples(self)
        if self.input_norm not in ("chirp", "global"):
            raise ValueError(f"unknown input_norm {self.input_norm!r}")
        if self.front_end not in ("channels", "beams"):
            raise ValueError(f"unknown front_end {self.front_end!r}")
        if self.front_end == "beams" and self.n_rx % self.n_tx:
            raise ValueError("beams need the channels to be n_tx groups of receivers")
        if self.prefixes[-1] != self.n_chirps or list(self.prefixes) != sorted(set(self.prefixes)):
            raise ValueError("prefixes must be strictly increasing and end at n_chirps")
        if self.n_chirps % self.exit_block:
            raise ValueError("n_chirps must be a multiple of exit_block")

    def _ssm(self) -> dict:
        return dict(d_state=self.d_state, d_conv=self.d_conv, expand=self.expand)


class Beamformer(nn.Module):
    """Learned complex combination of the receive channels (ours, not in the paper).

    The receiver SSMs pool every channel over fast time on its own, which
    keeps a channel's energy but not its phase relative to the other
    channels. With Doppler-division multiplexing (RADIal) every receiver
    hears all transmitters at once, so the energy of a receiver already
    depends on the direction of arrival. A TDM-MIMO radar records one
    TX-RX pair per virtual channel, and the direction is in the phases
    alone. Combining the channels linearly, sample by sample, turns those
    phase differences into energy differences that survive the pooling.

    The combination is a complex ``n_rx x n_rx`` matrix, learned with the
    rest of the model and initialised as a unitary DFT across the
    transmitters of each receiver. Channels are taken as ``n_tx`` groups of
    receivers (TX-major, as `raven.data` reads them); on the AWR1843AOP the
    transmitters span azimuth, so every receiver's three channels start as
    three azimuth beams (0 and +-42 degrees at half-wavelength spacing).
    """

    def __init__(self, cfg: RavenConfig) -> None:
        super().__init__()
        n_rx = cfg.n_rx // cfg.n_tx
        tx = torch.arange(cfg.n_tx, dtype=torch.float64)
        dft = torch.exp(-2j * torch.pi * tx[:, None] * tx[None] / cfg.n_tx) / cfg.n_tx**0.5
        weight = torch.kron(dft, torch.eye(n_rx, dtype=torch.complex128))  # beam, channel
        self.weight = nn.Parameter(torch.stack([weight.real, weight.imag]).float())

    def forward(self, x: Tensor) -> Tensor:
        """Beams ``(batch, chirps, n_rx, samples, 2)`` from channels of the same shape."""
        real, imag = self.weight
        x_real, x_imag = x[..., 0], x[..., 1]
        mix = lambda w, v: torch.einsum("oc,bkcs->bkos", w, v)  # noqa: E731
        return torch.stack(
            [mix(real, x_real) - mix(imag, x_imag), mix(real, x_imag) + mix(imag, x_real)], dim=-1
        )

    def macs(self, n_samples: int) -> int:
        """Multiply-accumulates per chirp."""
        return 4 * self.weight.shape[1] * self.weight.shape[2] * n_samples


class ChannelEncoder(nn.Module):
    """Stage 1: one fast-time SSM per receive channel (paper Sec. 3.2.1).

    For chirp ``k`` and receiver ``r`` the I/Q sequence
    ``x_{r,k} in R^{N_s x 2}`` is passed through that receiver's own SSM and
    average-pooled over fast time::

        f_{r,k} = Pool_K(SSM_r(x_{r,k})) in R^{K x 2}

    Chirps are independent at this stage, so they are folded into the batch.
    """

    def __init__(self, cfg: RavenConfig) -> None:
        super().__init__()
        self.tokens = cfg.rx_tokens
        self.ssm = Mamba(2, groups=cfg.n_rx, **cfg._ssm())

    def forward(self, x: Tensor) -> Tensor:
        """Summarise every chirp of every receiver.

        Args:
            x: I/Q samples, ``(batch, chirps, n_rx, samples, 2)``.

        Returns:
            ``(batch, chirps, n_rx, 2 * rx_tokens)``.
        """
        batch, chirps, n_rx, samples, _ = x.shape
        y = self.ssm(x.reshape(batch * chirps, n_rx, samples, 2))
        if self.tokens == 1:
            f = y.mean(dim=2)
        else:
            f = F.adaptive_avg_pool1d(y.flatten(0, 1).transpose(1, 2), self.tokens)
            f = f.transpose(1, 2)
        return f.reshape(batch, chirps, n_rx, 2 * self.tokens)

    def macs(self, n_samples: int) -> int:
        """Multiply-accumulates per chirp."""
        return n_samples * self.ssm.macs()


class AntennaMixer(nn.Module):
    """Stage 2: cross-antenna attention and virtual-MIMO expansion (Sec. 3.2.2).

    With RX tokens ``H = W_in F_k + E_rx`` and learnable TX queries ``Q``::

        T~ = Q + Attn(q=LN(Q), k=LN(H), v=H)
        T  = T~ + FFN(LN(T~))
        p_{r,t} = W_pair [h_r ; t_t]            for every (r, t) pair
        y_k = LN(vec(P))                        in R^{2 N_rx N_tx}

    followed, if ``chirp_token_dim`` is set, by a linear reduction of ``y_k``.

    `W_pair` acts on a concatenation, so ``p_{r,t} = W_h h_r + W_t t_t + b``;
    the two halves are applied before the pairs are formed, which gives the
    same result as materialising all ``N_rx N_tx`` concatenations.
    """

    def __init__(self, cfg: RavenConfig) -> None:
        super().__init__()
        d = cfg.mixer_dim
        self.dim, self.n_rx, self.n_tx = d, cfg.n_rx, cfg.n_tx
        self.embed = nn.Linear(2 * cfg.rx_tokens, d)
        self.rx_embedding = nn.Parameter(torch.randn(cfg.n_rx, d))
        self.tx_queries = nn.Parameter(torch.randn(cfg.n_tx, d))
        self.norm_query = nn.LayerNorm(d)
        self.norm_key = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, cfg.mixer_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.mixer_ffn_mult * d), nn.SiLU(), nn.Linear(cfg.mixer_ffn_mult * d, d)
        )
        self.pair = nn.Linear(2 * d, 2)
        pairs = 2 * cfg.n_rx * cfg.n_tx
        self.norm_out = nn.LayerNorm(pairs)
        self.reduce = nn.Linear(pairs, cfg.chirp_token_dim) if cfg.chirp_token_dim else None
        self.out_dim = cfg.chirp_token_dim or pairs
        if self.reduce is not None:
            # Keeps the unit scale of the normalised pair features (see `ChirpEncoder`).
            nn.init.normal_(self.reduce.weight, std=pairs**-0.5)
            nn.init.zeros_(self.reduce.bias)

    def forward(self, f: Tensor) -> Tensor:
        """Fuse the receivers of each chirp.

        Args:
            f: per-RX summaries, ``(batch, chirps, n_rx, 2 * rx_tokens)``.

        Returns:
            Per-chirp tokens, ``(batch, chirps, out_dim)``.
        """
        batch, chirps = f.shape[:2]
        h = self.embed(f.flatten(0, 1)) + self.rx_embedding
        q = self.tx_queries.expand(h.shape[0], -1, -1)
        attended, _ = self.attention(self.norm_query(q), self.norm_key(h), h, need_weights=False)
        t = q + attended
        t = t + self.ffn(self.norm_ffn(t))

        w_rx, w_tx = self.pair.weight.split(self.dim, dim=1)
        p = F.linear(h, w_rx).unsqueeze(2) + F.linear(t, w_tx, self.pair.bias).unsqueeze(1)
        y = self.norm_out(p.flatten(1))
        if self.reduce is not None:
            y = self.reduce(y)
        return y.view(batch, chirps, self.out_dim)

    def macs(self) -> int:
        """Multiply-accumulates per chirp."""
        d, n_rx, n_tx = self.dim, self.n_rx, self.n_tx
        embed = n_rx * self.embed.in_features * d
        # Query/key/value/output projections, attention scores, weighted sum.
        attention = (2 * n_tx + 2 * n_rx) * d * d + 2 * n_tx * n_rx * d
        ffn = 2 * n_tx * d * self.ffn[0].out_features
        pair = (n_rx + n_tx) * d * 2
        reduce = self.reduce.in_features * self.reduce.out_features if self.reduce else 0
        return embed + attention + ffn + pair + reduce


class ChirpEncoder(nn.Module):
    """Stage 3: chirp-wise (slow-time) SSM backbone (Sec. 3.2.3).

    ::

        z_k = SiLU(W_pre SiLU(W_red y_k))       in R^D
        Z*  = SSM(Z)                            in R^{N_c x D}

    The SSM keeps a compact state while reading the chirps in order, so the
    latents can be produced online; `forward` therefore accepts and returns
    the recurrent state.

    The two token layers are initialised to preserve the scale of their input
    (He initialisation). With PyTorch's default, which loses a factor of
    about three per layer, the tokens would reach the SSM near 0.05 instead
    of the unit scale a Mamba block is initialised for.
    """

    def __init__(self, cfg: RavenConfig, in_dim: int) -> None:
        super().__init__()
        d = cfg.d_model
        self.pre = nn.Sequential(nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        for layer in (self.pre[0], self.pre[2]):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        self.ssm = Mamba(d, **cfg._ssm())

    def forward(
        self, y: Tensor, state: MambaState | None = None, return_state: bool = False
    ) -> Tensor | tuple[Tensor, MambaState]:
        """Encode per-chirp tokens ``(batch, chirps, in_dim)`` into latents
        ``(batch, chirps, d_model)``, optionally continuing from `state`."""
        return self.ssm(self.pre(y), state, return_state)

    def macs(self) -> int:
        """Multiply-accumulates per chirp."""
        linear = sum(m.in_features * m.out_features for m in self.pre if isinstance(m, nn.Linear))
        return linear + self.ssm.macs()


class GridDecoder(nn.Module):
    """Stages 4 and 5 for one task: spatial projection and CNN head (Sec. 3.2.4).

    ::

        U = Conv1D_{D -> HW}(Z*^T)              in R^{HW x L}
        S = reshape(Pool_T(U))                  in R^{T x H x W}
        map = Conv_1x1(Up(CLS(Up(CLS(S)))))     CLS = Conv3x3 - LN - SiLU

    The 1x1 `Conv1D` and the average pooling over chirps are both linear, so
    they commute. We pool first and project the ``T`` pooled tokens instead of
    all ``L`` chirps: the result is identical, at a fraction of the cost.

    LN is layer normalisation over ``(C, H, W)`` with per-channel affine
    parameters (`nn.GroupNorm` with one group).
    """

    def __init__(self, cfg: RavenConfig, out_shape: tuple[int, int], out_channels: int) -> None:
        super().__init__()
        (h, w), t, (c1, c2) = cfg.grid, cfg.pool_bins, cfg.decoder_channels
        self.grid, self.bins, self.out_shape = (h, w), t, tuple(out_shape)
        self.mid_shape = (2 * h, 2 * w)
        self.project = nn.Conv1d(cfg.d_model, h * w, kernel_size=1)
        self.block1 = nn.Sequential(nn.Conv2d(t, c1, 3, padding=1), nn.GroupNorm(1, c1), nn.SiLU())
        self.block2 = nn.Sequential(nn.Conv2d(c1, c2, 3, padding=1), nn.GroupNorm(1, c2), nn.SiLU())
        self.head = nn.Conv2d(c2, out_channels, kernel_size=1)

    def pool(self, z: Tensor) -> Tensor:
        """Average latents ``(batch, L, D)`` into ``(batch, D, T)`` chirp bins."""
        return F.adaptive_avg_pool1d(z.transpose(1, 2), self.bins)

    def forward(self, pooled: Tensor) -> Tensor:
        """Decode pooled latents ``(batch, D, T)`` into ``(batch, channels, H', W')``."""
        s = self.project(pooled).transpose(1, 2).reshape(-1, self.bins, *self.grid)
        a = F.interpolate(self.block1(s), size=self.mid_shape, mode="bilinear", align_corners=False)
        a = F.interpolate(self.block2(a), size=self.out_shape, mode="bilinear", align_corners=False)
        return self.head(a)

    def macs(self, projected_tokens: int | None = None) -> int:
        """Multiply-accumulates per decoded map.

        Args:
            projected_tokens: number of tokens sent through the projection;
                ``None`` is this implementation (``T`` pooled tokens). Pass
                the prefix length to count the project-then-pool order in
                which the paper states the operation.
        """
        tokens = self.bins if projected_tokens is None else projected_tokens
        (h, w), mid, out = self.grid, self.mid_shape, self.out_shape
        c1, c2 = self.block1[0].out_channels, self.block2[0].out_channels
        project = tokens * self.project.in_channels * h * w
        conv1 = h * w * 9 * self.bins * c1
        conv2 = mid[0] * mid[1] * 9 * c1 * c2
        # Bilinear interpolation: four taps per output value.
        upsample = 4 * (mid[0] * mid[1] * c1 + out[0] * out[1] * c2)
        head = out[0] * out[1] * c2 * self.head.out_channels
        return project + conv1 + conv2 + upsample + head


class Raven(nn.Module):
    """RAVEN encoder with detection and free-space decoders.

    Outputs are raw maps (`raven.tasks.Maps`): a detection map of a
    classification logit and two regression channels (range and azimuth
    offsets, see `raven.tasks.encode_detections`), and a free-space logit.

    Args:
        cfg: architecture hyper-parameters; or, instead, its fields as
            keyword arguments (how the Hydra configuration builds the model).
        det_prior: initial foreground probability of the detection logit; the
            bias is set so that an untrained model predicts this everywhere,
            which keeps the focal loss well-behaved at the start of training.
    """

    def __init__(self, cfg: RavenConfig | None = None, det_prior: float = 0.01, **config) -> None:
        super().__init__()
        self.cfg = cfg = RavenConfig(**config) if cfg is None else cfg
        # Per-receiver RMS of the raw samples, used by the "global" input norm.
        self.register_buffer("input_scale", torch.ones(cfg.n_rx, 1, 1))
        self.beamformer = Beamformer(cfg) if cfg.front_end == "beams" else None
        self.channel_encoder = ChannelEncoder(cfg)
        self.mixer = AntennaMixer(cfg)
        self.chirp_encoder = ChirpEncoder(cfg, self.mixer.out_dim)
        self.det_decoder = GridDecoder(cfg, cfg.det_shape, out_channels=3)
        self.seg_decoder = GridDecoder(cfg, cfg.seg_shape, out_channels=1)
        with torch.no_grad():
            self.det_decoder.head.bias[0] = torch.logit(torch.tensor(det_prior))

    # ------------------------------------------------------------------ scale

    @staticmethod
    def inputs(frame: Frame[Tensor]) -> Tensor:
        """Model input of a batch: the raw samples as float, with each
        recording's static background removed."""
        return frame.iq.float() - frame.background.unsqueeze(1)

    def condition(self, x: Tensor) -> Tensor:
        """Scale raw samples ``(batch, chirps, n_rx, samples, 2)`` to unit RMS.

        Both variants treat every chirp on its own, so the encoder stays
        causal along the chirp axis.
        """
        if self.cfg.input_norm == "chirp":
            return x / x.square().mean(dim=(2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)
        return x / self.input_scale

    def front(self, x: Tensor) -> Tensor:
        """What the receiver SSMs see: conditioned samples, combined into
        beams with the ``"beams"`` front end."""
        x = self.condition(x)
        return x if self.beamformer is None else self.beamformer(x)

    @torch.no_grad()
    def calibrate(self, x: Tensor, batch_size: int = 8) -> dict[str, float]:
        """Data-dependent initialisation: unit scale where the stages meet.

        A Mamba block is initialised for tokens of unit scale, and in its
        reference architecture a normalisation layer precedes every block.
        RAVEN chains its blocks without one, and what a freshly initialised
        block puts out is small, by a factor that depends on the draw of its
        weights and on the data. On Tartan* the pooled features of a receiver
        come out anywhere between 0.003 and 7 (median 0.02), next to antenna
        embeddings of unit scale; and the chirp latents near 0.02, below the
        biases of the projection that decodes them. An untrained model then
        hardly depends on its input.

        Here the output projections of the receiver SSMs and of the chirp SSM
        are rescaled so that, on the frames `x`, the pooled features of every
        receiver and the chirp latents have unit RMS. Nothing is added to the
        architecture, and training is free to change the scales afterwards.
        With the ``"global"`` input norm, the input scale is measured on `x`
        as well.

        Args:
            x: training frames, ``(frames, chirps, n_rx, samples, 2)``.
            batch_size: frames sent through the receiver SSMs at a time.

        Returns:
            The RMS values that were divided out, and ``frame_variation``:
            the share of the latents' power that differs between frames (0
            for a model that ignores its input).
        """

        def rms(values: Tensor, dim: tuple[int, ...] | None = None) -> Tensor:
            return values.square().mean(dim=dim).sqrt()

        if self.cfg.input_norm == "global":
            self.input_scale.copy_(rms(x, dim=(0, 1, 3, 4)).view(-1, 1, 1))

        features = torch.cat([self.channel_encoder(self.front(c)) for c in x.split(batch_size)])
        feature_scale = rms(features, dim=(0, 1, 3))
        self.channel_encoder.ssm.out_proj /= feature_scale.view(-1, 1, 1)

        latents = self.chirp_encoder(self.mixer(features / feature_scale.view(-1, 1)))
        latent_scale = rms(latents)
        self.chirp_encoder.ssm.out_proj /= latent_scale
        latents = latents / latent_scale

        between_frames = latents.mean(dim=1) - latents.mean(dim=(0, 1))
        return {
            "input_scale": float(self.input_scale.mean()),
            "feature_scale": float(feature_scale.mean()),
            "latent_scale": float(latent_scale),
            "frame_variation": float(between_frames.square().mean() / latents.square().mean()),
        }

    # ------------------------------------------------------------------ encoder

    def encode(
        self, x: Tensor, state: MambaState | None = None, return_state: bool = False
    ) -> Tensor | tuple[Tensor, MambaState]:
        """Chirp-wise latents ``Z*``.

        Args:
            x: raw I/Q samples, ``(batch, chirps, n_rx, samples, 2)``, with
                the static background already removed where there is one.
            state: chirp-encoder state to continue from (streaming).
            return_state: also return the chirp-encoder state.

        Returns:
            Latents ``(batch, chirps, d_model)``; latent ``k`` depends only on
            chirps ``1..k`` (and on `state`).
        """
        f = self.channel_encoder(self.front(x))
        return self.chirp_encoder(self.mixer(f), state, return_state)

    # ------------------------------------------------------------------ decoders

    def decode(self, z: Tensor, prefixes: Sequence[int] | None = None) -> Maps[Tensor]:
        """Decode the task maps from chirp prefixes of the latents.

        Every prefix goes through the same projection and decoders (paper
        Sec. 3.3.1); they are evaluated as one batch.

        Args:
            z: latents ``(batch, chirps, d_model)``.
            prefixes: prefix lengths ``L``; ``None`` decodes all of `z`.

        Returns:
            The maps decoded from ``z[:, :L]`` for every ``L``.
        """
        prefixes = (z.shape[1],) if prefixes is None else tuple(prefixes)
        if max(prefixes) > z.shape[1]:
            raise ValueError(f"prefix {max(prefixes)} exceeds the {z.shape[1]} available chirps")
        maps = []
        for decoder in (self.det_decoder, self.seg_decoder):
            pooled = torch.cat([decoder.pool(z[:, :n]) for n in prefixes])
            decoded = decoder(pooled).unflatten(0, (len(prefixes), len(z)))  # prefix, batch, ...
            maps.append(decoded.transpose(0, 1))
        det, seg = maps
        return Maps(det=det, seg=seg[:, :, 0], prefixes=prefixes)

    def forward(self, frame: Frame[Tensor], prefixes: Sequence[int] | None = None) -> Maps[Tensor]:
        """Encode a batch of frames and decode it from each prefix in
        `prefixes` (default: the training prefixes of the configuration)."""
        prefixes = self.cfg.prefixes if prefixes is None else prefixes
        return self.decode(self.encode(self.inputs(frame)), prefixes)

    # ------------------------------------------------------------------ early exit

    @staticmethod
    def novelty(z: Tensor, bank: Tensor | None = None) -> Tensor:
        """Novelty ``d_L = min_{j<L} (1 - cos(z_L, z_j))`` of each latent.

        Args:
            z: latents ``(batch, chirps, d_model)``.
            bank: latents of chirps preceding `z`, if any.

        Returns:
            ``(batch, chirps)``. The very first chirp of a frame has no
            predecessor and gets ``nan``.
        """
        unit = F.normalize(z, dim=-1)
        earlier = unit if bank is None else torch.cat([F.normalize(bank, dim=-1), unit], dim=1)
        similarity = unit @ earlier.transpose(1, 2)
        # Chirp i of `z` may be compared with the first (offset + i) entries.
        offset = earlier.shape[1] - unit.shape[1]
        allowed = torch.ones_like(similarity[0], dtype=torch.bool).tril(offset - 1)
        closest = similarity.masked_fill(~allowed, -torch.inf).amax(dim=-1)
        return torch.where(closest.isfinite(), 1.0 - closest, torch.nan)

    def block_novelty(self, z: Tensor) -> Tensor:
        """Novelty of whole frames averaged over blocks of ``K`` chirps,
        ``(batch, n_chirps / K)``."""
        return self.novelty(z).unflatten(1, (-1, self.cfg.exit_block)).nanmean(dim=-1)

    def exit_length(self, z: Tensor, threshold: float | None = None) -> Tensor:
        """Early-exit prefix length of each frame (paper Sec. 3.3.2).

        The novelty is averaged over blocks of ``K`` chirps and the frame
        exits at the end of the first block whose mean is at most ``tau``::

            L_exit = K * min{m : mean(d_{(m-1)K+1 .. mK}) <= tau}

        Frames that never meet the criterion use all chirps.

        Args:
            z: latents of whole frames, ``(batch, n_chirps, d_model)``.
            threshold: ``tau``; defaults to the configured threshold.

        Returns:
            ``(batch,)`` integer prefix lengths, multiples of ``K``.
        """
        stable = self.block_novelty(z) <= self._threshold(threshold)
        stable[:, -1] = True
        return (stable.int().argmax(dim=1) + 1) * self.cfg.exit_block

    def _threshold(self, threshold: float | None) -> float:
        return self.cfg.exit_threshold if threshold is None else threshold

    @torch.no_grad()
    def infer_early_exit(
        self, x: Tensor, threshold: float | None = None
    ) -> tuple[Maps[Tensor], int]:
        """Streaming inference on one frame, stopping at the early exit.

        Chirps are consumed in blocks of ``K``; after each block the novelty
        criterion is evaluated and, once met, the maps are decoded from the
        chirps read so far. Later chirps are never touched, which is where
        the compute saving comes from. The result equals
        ``decode(encode(x), [exit_length])``.

        Args:
            x: raw I/Q samples of a single frame,
                ``(1, n_chirps, n_rx, samples, 2)``.
            threshold: ``tau``; defaults to the configured threshold.

        Returns:
            The maps decoded at the exit, and the number of chirps consumed.
        """
        block, state, latents = self.cfg.exit_block, None, []
        for start in range(0, x.shape[1], block):
            bank = torch.cat(latents, dim=1) if latents else None
            z, state = self.encode(x[:, start : start + block], state, return_state=True)
            latents.append(z)
            if self.novelty(z, bank).nanmean() <= self._threshold(threshold):
                break
        z = torch.cat(latents, dim=1)
        return self.decode(z), z.shape[1]

    # ------------------------------------------------------------------ accounting

    def complexity(self, n_chirps: int | None = None) -> dict[str, dict[str, float]]:
        """Parameters and multiply-accumulates of each stage for one frame.

        Args:
            n_chirps: chirps processed (an early exit processes fewer);
                defaults to the full frame.

        Returns:
            ``{stage: {"params": ..., "macs": ...}}`` plus a ``"total"`` entry.
            The decoder entry also carries ``"macs_project_then_pool"``, the
            cost in the order the paper states the projection.
        """
        n = self.cfg.n_chirps if n_chirps is None else n_chirps
        decoders = (self.det_decoder, self.seg_decoder)
        stages = {}
        if self.beamformer is not None:
            stages["beamformer"] = (self.beamformer, n * self.beamformer.macs(self.cfg.n_samples))
        stages |= {
            "channel_ssm": (
                self.channel_encoder,
                n * self.channel_encoder.macs(self.cfg.n_samples),
            ),
            "antenna_mixer": (self.mixer, n * self.mixer.macs()),
            "chirp_ssm": (self.chirp_encoder, n * self.chirp_encoder.macs()),
            "decoders": (nn.ModuleList(decoders), sum(d.macs() for d in decoders)),
        }
        report = {
            name: {"params": sum(p.numel() for p in module.parameters()), "macs": macs}
            for name, (module, macs) in stages.items()
        }
        report["decoders"]["macs_project_then_pool"] = sum(d.macs(n) for d in decoders)
        report["total"] = {
            key: sum(stage[key] for stage in report.values()) for key in ("params", "macs")
        }
        return report


def knee_threshold(curve: Sequence[float]) -> float:
    """Early-exit threshold at the knee of a mean block-novelty curve.

    The paper reads its threshold off the knee of the novelty curve of
    non-test data: novelty falls quickly over the first chirps and then
    levels out. The knee is taken as the block that lies farthest below the
    straight line joining the first and the last block, and the threshold is
    the mean novelty there, so that an average frame exits at the knee.
    """
    chord = torch.linspace(curve[0], curve[-1], len(curve), dtype=torch.float64)
    return float(curve[int(torch.argmax(chord - torch.tensor(curve, dtype=torch.float64)))])
