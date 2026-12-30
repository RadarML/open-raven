"""Unit tests for the SSM block, the RAVEN model and the task layer (CPU, synthetic data)."""

import dataclasses
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from raven.model import Beamformer, Raven, RavenConfig, knee_threshold
from raven.ssm import Mamba
from raven.tasks import (
    DetectionMeter,
    Frame,
    Maps,
    PolarGrid,
    RavenObjective,
    SegmentationMeter,
    constant_mask,
    decode_detections,
    encode_detections,
    focal_loss,
    freespace_mask,
    jaccard_loss,
    score_mask,
)

TINY = RavenConfig(
    n_rx=3, n_tx=2, n_samples=24, n_chirps=16, mixer_dim=16, mixer_heads=4, chirp_token_dim=8,
    d_model=32, grid=(4, 6), pool_bins=4, det_shape=(16, 24), seg_shape=(32, 24),
    prefixes=(4, 8, 16), exit_block=4,
)  # fmt: skip
# Four receivers in two TX groups, with the beam front end.
TINY_BEAMS = dataclasses.replace(TINY, n_rx=4, front_end="beams")
GRID = PolarGrid(range_max=20.0, azimuth_fov=100.0, det_shape=(128, 224), seg_shape=(256, 224))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def tiny_frame(batch: int = 2, cfg: RavenConfig = TINY) -> torch.Tensor:
    return torch.randn(batch, cfg.n_chirps, cfg.n_rx, cfg.n_samples, 2)


def tiny_batch(batch: int = 2, cfg: RavenConfig = TINY) -> Frame:
    """Frames with random samples, a background, and one object each."""
    grid = PolarGrid(20.0, 100.0, cfg.det_shape, cfg.seg_shape)
    objects = torch.tensor([[5.0, 10.0]]).expand(batch, 1, 2)
    det = torch.from_numpy(encode_detections(objects[0].numpy(), grid))
    return Frame(
        iq=(tiny_frame(batch, cfg) * 100).to(torch.int16),
        background=torch.randn(batch, cfg.n_rx, cfg.n_samples, 2),
        det=det.expand(batch, *det.shape).clone(),
        boundary=torch.full((batch, cfg.seg_shape[1]), 12.0),
        objects=objects.clone(),
        n_objects=torch.ones(batch, dtype=torch.int64),
        trace=torch.zeros(batch, dtype=torch.int64),
        frame=torch.arange(batch),
    )


# ------------------------------------------------------------------------- SSM


def naive_mamba(block: Mamba, x: torch.Tensor) -> torch.Tensor:
    """The block's defining equations, written out with explicit loops (one group)."""
    assert block.groups == 1
    e, n, r, k = block.d_inner, block.d_state, block.dt_rank, block.d_conv
    a = -torch.exp(block.A_log[0])
    out = torch.zeros_like(x)
    for b in range(x.shape[0]):
        xz = x[b] @ block.in_proj[0].T
        xs, z = xz[:, :e], xz[:, e:]
        padded = torch.cat([torch.zeros(k - 1, e, dtype=x.dtype), xs])
        h = torch.zeros(e, n, dtype=x.dtype)
        for t in range(x.shape[1]):
            window = padded[t : t + k]  # inputs t-k+1 .. t
            conv = (window * block.conv_weight.view(e, k).T).sum(0) + block.conv_bias
            u = F.silu(conv)
            proj = block.x_proj[0] @ u
            dt = F.softplus(block.dt_proj_weight[0] @ proj[:r] + block.dt_proj_bias[0])
            b_t, c_t = proj[r : r + n], proj[r + n :]
            h = torch.exp(dt[:, None] * a) * h + (dt * u)[:, None] * b_t[None, :]
            y = h @ c_t + block.D[0] * u
            out[b, t] = block.out_proj[0] @ (y * F.silu(z[t]))
    return out


def test_mamba_matches_defining_equations():
    block = Mamba(d_model=6, d_state=5, d_conv=4, expand=2).double()
    x = torch.randn(2, 9, 6, dtype=torch.float64)
    torch.testing.assert_close(block(x), naive_mamba(block, x), rtol=1e-10, atol=1e-12)


def test_mamba_streaming_paths_agree():
    block = Mamba(d_model=6, groups=3, d_state=5).double()
    x = torch.randn(2, 3, 17, 6, dtype=torch.float64)
    full, final = block(x, return_state=True)

    state, steps = block.init_state(2, dtype=torch.float64), []
    for t in range(x.shape[2]):
        y, state = block.step(x[:, :, t], state)
        steps.append(y)
    torch.testing.assert_close(torch.stack(steps, dim=2), full, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(state.ssm, final.ssm, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(state.conv, final.conv, rtol=1e-10, atol=1e-12)

    # Chunked processing with state hand-over, including chunks shorter than the kernel.
    state, chunks = None, []
    for chunk in x.split([1, 2, 5, 9], dim=2):
        y, state = block(chunk, state, return_state=True)
        chunks.append(y)
    torch.testing.assert_close(torch.cat(chunks, dim=2), full, rtol=1e-10, atol=1e-12)


def test_mamba_is_causal():
    block = Mamba(d_model=4, groups=2).double()
    x = torch.randn(1, 2, 12, 4, dtype=torch.float64)
    changed = x.clone()
    changed[:, :, 7:] += 1.0
    y, y_changed = block(x), block(changed)
    torch.testing.assert_close(y[:, :, :7], y_changed[:, :, :7], rtol=0, atol=0)
    assert not torch.allclose(y[:, :, 7:], y_changed[:, :, 7:])


def test_mamba_groups_are_independent_blocks():
    grouped = Mamba(d_model=4, groups=3).double()
    x = torch.randn(2, 3, 10, 4, dtype=torch.float64)
    y = grouped(x)
    for g in range(3):
        single = Mamba(d_model=4).double()
        e = single.d_inner
        with torch.no_grad():
            for name, param in single.named_parameters():
                source = getattr(grouped, name)
                if name.startswith("conv"):
                    param.copy_(source[g * e : (g + 1) * e])
                else:
                    param.copy_(source[g : g + 1])
        torch.testing.assert_close(single(x[:, g]), y[:, g], rtol=1e-10, atol=1e-12)

    changed = x.clone()
    changed[:, 0] += 1.0
    torch.testing.assert_close(grouped(changed)[:, 1:], y[:, 1:], rtol=0, atol=0)


@pytest.mark.parametrize(("d_model", "expected"), [(2, 252), (256, 437_760)])
def test_mamba_parameter_count_matches_reference(d_model, expected):
    """`mamba_ssm.Mamba(d_model)` has 252 parameters for d=2 and 437,760 for d=256."""
    assert sum(p.numel() for p in Mamba(d_model).parameters()) == expected
    assert sum(p.numel() for p in Mamba(d_model, groups=5).parameters()) == 5 * expected


def test_mamba_initialisation_follows_reference():
    block = Mamba(d_model=64, groups=2)
    dt = F.softplus(block.dt_proj_bias)
    assert dt.min() >= 1e-3 * 0.999 and dt.max() <= 1e-1 * 1.001
    expected = torch.log(torch.arange(1.0, 17.0)).expand(2, 128, 16)
    torch.testing.assert_close(block.A_log.detach(), expected)
    assert torch.all(block.D == 1)
    assert block.dt_proj_weight.abs().max() <= block.dt_rank**-0.5
    assert block.in_proj.abs().max() <= 1 / math.sqrt(64)


def test_mamba_matches_mamba_ssm_when_available():
    mamba_ssm = pytest.importorskip("mamba_ssm")
    if not torch.cuda.is_available():
        pytest.skip("mamba_ssm needs CUDA")
    reference = mamba_ssm.Mamba(d_model=32).cuda()
    ours = Mamba(d_model=32).cuda()
    with torch.no_grad():
        ours.in_proj.copy_(reference.in_proj.weight[None])
        ours.conv_weight.copy_(reference.conv1d.weight)
        ours.conv_bias.copy_(reference.conv1d.bias)
        ours.x_proj.copy_(reference.x_proj.weight[None])
        ours.dt_proj_weight.copy_(reference.dt_proj.weight[None])
        ours.dt_proj_bias.copy_(reference.dt_proj.bias[None])
        ours.A_log.copy_(reference.A_log[None])
        ours.D.copy_(reference.D[None])
        ours.out_proj.copy_(reference.out_proj.weight[None])
    x = torch.randn(2, 50, 32, device="cuda")
    torch.testing.assert_close(ours(x), reference(x), rtol=1e-4, atol=1e-5)


# ----------------------------------------------------------------------- model


@pytest.mark.parametrize("cfg", [TINY, TINY_BEAMS], ids=["channels", "beams"])
def test_output_shapes_and_gradients(cfg):
    model = Raven(cfg)
    batch = tiny_batch(cfg=cfg)
    maps = model(batch)
    assert maps.prefixes == cfg.prefixes
    assert maps.det.shape == (2, len(cfg.prefixes), 3, *cfg.det_shape)
    assert maps.seg.shape == (2, len(cfg.prefixes), *cfg.seg_shape)
    # The input is the raw signal less the background.
    x = batch.iq.float() - batch.background[:, None]
    torch.testing.assert_close(model.decode(model.encode(x), cfg.prefixes).det, maps.det)
    (maps.det.square().mean() + maps.seg.square().mean()).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, f"{name} receives no gradient"


def test_untrained_detector_predicts_the_prior():
    det, _ = Raven(TINY, det_prior=0.01)(tiny_batch()).at(TINY.n_chirps)
    # The head bias dominates at initialisation, up to the (small) feature term.
    assert torch.sigmoid(det[:, 0]).mean().item() == pytest.approx(0.01, abs=0.02)


def test_model_from_keyword_configuration():
    """How the Hydra configuration builds the model: fields as keyword arguments."""
    fields = dataclasses.asdict(TINY)
    model = Raven(**{k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()})
    assert model.cfg == TINY


@pytest.mark.parametrize("cfg", [TINY, TINY_BEAMS], ids=["channels", "beams"])
def test_latents_are_causal_in_chirps(cfg):
    """A prefix of the frame gives the same latents as the prefix of the full encoding."""
    model = Raven(cfg).double().eval()
    x = tiny_frame(cfg=cfg).double()
    z = model.encode(x)
    for length in cfg.prefixes:
        torch.testing.assert_close(
            model.encode(x[:, :length]), z[:, :length], rtol=1e-9, atol=1e-11
        )


def test_prefix_decoding_uses_only_the_prefix():
    model = Raven(TINY).double().eval()
    x = tiny_frame().double()
    outputs = model.decode(model.encode(x), TINY.prefixes)
    for length in TINY.prefixes:
        alone = model.decode(model.encode(x[:, :length]))
        for a, b in zip(alone.at(length), outputs.at(length), strict=True):
            torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)


def test_pool_then_project_equals_project_then_pool():
    """The decoder's order of projection and chirp pooling does not change the result."""
    decoder = Raven(TINY).double().det_decoder
    for length in (5, 8, 16):  # including a length that the pooling bins do not divide
        z = torch.randn(2, length, TINY.d_model, dtype=torch.float64)
        paper_order = F.adaptive_avg_pool1d(decoder.project(z.transpose(1, 2)), decoder.bins)
        torch.testing.assert_close(
            decoder.project(decoder.pool(z)), paper_order, rtol=1e-10, atol=1e-12
        )


def brute_force_novelty(z: torch.Tensor) -> torch.Tensor:
    d = torch.full(z.shape[:2], float("nan"), dtype=z.dtype)
    for b in range(z.shape[0]):
        for i in range(1, z.shape[1]):
            cos = F.cosine_similarity(z[b, i : i + 1], z[b, :i], dim=-1)
            d[b, i] = (1 - cos).min()
    return d


def test_novelty_and_exit_rule():
    model = Raven(TINY).double()
    z = torch.randn(3, TINY.n_chirps, TINY.d_model, dtype=torch.float64)
    z[1, 4:] = z[1, 3]  # frame 1 stops changing after its first block
    z[2] = z[2, 0]  # frame 2 never changes
    novelty = Raven.novelty(z)
    torch.testing.assert_close(novelty, brute_force_novelty(z), equal_nan=True, atol=1e-12, rtol=0)

    # Split evaluation against a bank of earlier chirps gives the same scores.
    split = torch.cat([Raven.novelty(z[:, :6]), Raven.novelty(z[:, 6:], bank=z[:, :6])], dim=1)
    torch.testing.assert_close(split, novelty, equal_nan=True, atol=1e-12, rtol=0)

    # Random directions in 32-D are far apart: frame 0 runs to the end; frame 1
    # exits after the first block in which nothing is new; frame 2 at once.
    assert model.exit_length(z).tolist() == [16, 8, 4]


def test_streaming_early_exit_matches_batch_computation():
    model = Raven(TINY).double().eval()
    x = tiny_frame(1).double()
    z = model.encode(x)
    scores = model.block_novelty(z)[0]
    assert scores.shape == (TINY.n_chirps // TINY.exit_block,)
    # Thresholds that make the frame exit at once, at intermediate blocks, and never. They
    # lie between the block scores, clear of the rounding differences of the streamed path.
    ordered = scores.sort().values
    between = ((ordered[:-1] + ordered[1:]) / 2).tolist()
    thresholds = [ordered[-1].item() * 2, *between, ordered[0].item() / 2]
    lengths = set()
    for threshold in thresholds:
        length = int(model.exit_length(z, threshold))
        maps, consumed = model.infer_early_exit(x, threshold)
        assert consumed == length and maps.prefixes == (length,)
        reference = model.decode(z, [length])
        torch.testing.assert_close(maps.det, reference.det, rtol=1e-8, atol=1e-10)
        torch.testing.assert_close(maps.seg, reference.seg, rtol=1e-8, atol=1e-10)
        lengths.add(length)
    assert {TINY.exit_block, TINY.n_chirps} <= lengths
    # Without an argument the configured threshold applies.
    configured = Raven(dataclasses.replace(TINY, exit_threshold=thresholds[0])).double()
    configured.load_state_dict(model.state_dict())
    assert int(configured.exit_length(z)) == TINY.exit_block
    assert configured.infer_early_exit(x)[1] == TINY.exit_block


def test_beams_start_as_a_unitary_dft_across_transmitters():
    cfg = RavenConfig(n_rx=12, n_tx=3)  # the AWR1843AOP: 3 TX x 4 RX, TX-major
    beamformer = Beamformer(cfg)
    x = torch.randn(2, 5, 12, 64, 2)
    beams = beamformer(x)
    # Unitary: the energy of every sample is kept, so is the input scaling.
    torch.testing.assert_close(beams.square().sum(dim=(2, 4)), x.square().sum(dim=(2, 4)))
    # A plane wave whose phase advances by 2 pi k / 3 from one transmitter to the
    # next ends up in beam k of each receiver, and only there.
    for k in range(3):
        tx = torch.arange(12) // 4
        phase = 2 * torch.pi * k * tx / 3  # the same for every receiver
        tone = torch.exp(1j * (phase[:, None] + 0.3 * torch.arange(64)[None]))
        x = torch.stack([tone.real, tone.imag], dim=-1).float()[None, None]
        with torch.no_grad():
            energy = beamformer(x).square().sum(dim=(0, 1, 3, 4)).view(3, 4)  # beam, receiver
        assert torch.allclose(energy[k], torch.full((4,), 3.0 * 64), rtol=1e-4)
        assert energy.sum() == pytest.approx(energy[k].sum().item(), rel=1e-4)
    assert beamformer.macs(512) == 4 * 144 * 512
    with pytest.raises(ValueError, match="groups"):
        RavenConfig(n_rx=16, n_tx=3, front_end="beams")


def test_paper_configuration_parameter_counts():
    """The default configuration reproduces the paper's RADIal model size.

    Paper (supplementary, per block, in millions): channel SSM 0.005, antenna mixer 0.065,
    chirp SSM 0.514, decoder 0.927; total 1.51 M.
    """
    report = Raven(RavenConfig()).complexity()
    assert report["channel_ssm"]["params"] == 16 * 252
    assert report["antenna_mixer"]["params"] == 65_442
    assert report["chirp_ssm"]["params"] == 512_000
    assert report["decoders"]["params"] == 925_876
    assert report["total"]["params"] == 1_507_350
    assert round(report["total"]["params"] / 1e6, 2) == 1.51
    # The projection dominates the paper-order decoder cost: 2 x 256 chirps x 256 x 1792 MACs.
    assert report["decoders"]["macs_project_then_pool"] > 2 * 256 * 256 * 1792
    assert report["decoders"]["macs"] < report["decoders"]["macs_project_then_pool"] / 5


def test_complexity_scales_with_chirps():
    model = Raven(TINY)
    full, half = model.complexity(), model.complexity(TINY.n_chirps // 2)
    for stage in ("channel_ssm", "antenna_mixer", "chirp_ssm"):
        assert half[stage]["macs"] * 2 == full[stage]["macs"]
    assert half["decoders"]["macs"] == full["decoders"]["macs"]
    assert half["total"]["params"] == full["total"]["params"]


def test_chirp_normalisation_removes_the_level_of_every_chirp():
    model = Raven(TINY).eval()
    x = tiny_frame()
    gain = torch.rand(2, TINY.n_chirps, 1, 1, 1) * 100 + 0.01
    assert model.condition(x * gain).square().mean(dim=(2, 3, 4)).allclose(torch.ones(2, 16))
    torch.testing.assert_close(model.encode(x * gain), model.encode(x), rtol=1e-4, atol=1e-5)


def test_global_normalisation_uses_the_calibrated_receiver_scales():
    model = Raven(dataclasses.replace(TINY, input_norm="global")).eval()
    scale = torch.tensor([0.5, 20.0, 300.0]).view(3, 1, 1)
    x = tiny_frame(batch=8) * scale
    report = model.calibrate(x)
    torch.testing.assert_close(model.input_scale, scale, rtol=0.05, atol=0)
    assert report["input_scale"] == pytest.approx(scale.mean().item(), rel=0.05)
    per_receiver = model.condition(x).square().mean(dim=(0, 1, 3, 4)).sqrt()
    torch.testing.assert_close(per_receiver, torch.ones(3), rtol=1e-5, atol=0)
    with pytest.raises(ValueError, match="input_norm"):
        dataclasses.replace(TINY, input_norm="frame")


def test_calibration_brings_features_and_latents_to_unit_scale():
    model = Raven(TINY).eval()
    x = tiny_frame(batch=8)
    untouched = {
        name: value.clone()
        for name, value in model.state_dict().items()
        if not name.endswith("ssm.out_proj")
    }
    before = model.encode(x)
    report = model.calibrate(x, batch_size=3)

    features = model.channel_encoder(model.condition(x))
    per_receiver = features.square().mean(dim=(0, 1, 3)).sqrt()
    torch.testing.assert_close(per_receiver, torch.ones(TINY.n_rx), rtol=1e-4, atol=0)
    latents = model.encode(x)
    assert latents.square().mean().sqrt().item() == pytest.approx(1.0, rel=1e-4)
    # Only the two output projections changed, and by the reported factors.
    for name, value in untouched.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert report["feature_scale"] < 1 and report["latent_scale"] < 1
    assert not torch.allclose(latents, before)
    # The frames are independent noise, which the latents must reflect.
    assert 0 < report["frame_variation"] < 1
    # Calibrating a calibrated model changes nothing.
    again = model.calibrate(x)
    assert again["feature_scale"] == pytest.approx(1.0, rel=1e-4)
    assert again["latent_scale"] == pytest.approx(1.0, rel=1e-4)


def test_chirp_tokens_keep_unit_scale_at_initialisation():
    """The layers between the mixer's normalisation and the chirp SSM preserve the scale."""
    cfg = RavenConfig()
    model = Raven(cfg)
    features = torch.randn(4, 64, cfg.n_rx, 2)
    with torch.no_grad():
        tokens = model.chirp_encoder.pre(model.mixer(features))
    assert 0.6 < tokens.square().mean().sqrt().item() < 1.2


def test_configuration():
    import hydra

    from raven.run import config

    def make(cfg, name):
        return hydra.utils.instantiate(cfg[name], _convert_="all")

    cfg = config(["meta.version=test"])
    grid, model, labels = (make(cfg, k) for k in ("grid", "model", "labels"))
    # The model's maps follow the grid, the labels' frame length follows the model.
    assert model.cfg.det_shape == grid.det_shape == (128, 224)
    assert model.cfg.seg_shape == grid.seg_shape and labels.n_chirps == model.cfg.n_chirps
    assert labels.object_depth == (1.0, 3.0, 1.5, 5.0)
    assert sum(p.numel() for p in model.parameters()) == 1_494_902
    datasets = cfg.datamodule.dataset
    assert [datasets[k].split for k in ("train", "val", "test")] == ["train", "val", "test"]
    assert (datasets.train.stride, datasets.val.stride, datasets.test.stride) == (1, 4, 4)
    assert datasets.val.samples == 2000 and "samples" not in datasets.test

    variant = config(
        [
            "meta.version=test",
            "model.front_end=beams",
            "grid.det_radius=[1,22]",
            "data.background=false",
        ]
    )
    assert make(variant, "model").cfg.front_end == "beams"
    assert make(variant, "grid").det_radius == (1, 22)
    assert variant.datamodule.dataset.test.background is False
    module = make(variant, "lightningmodule")
    assert module.objective.grid.det_radius == (1, 22) and module.val_prefixes == (32, 64, 256)
    transforms = make(variant, "transforms")
    assert transforms.sample.grid.det_radius == (1, 22)


def test_constant_mask_baseline():
    width = GRID.seg_shape[1]
    # Free up to 10 m in two training frames out of three: the mask is "free below 10 m".
    mask = constant_mask(np.repeat([[10.0], [10.0], [2.0]], width, axis=1).astype(np.float32), GRID)
    assert mask.shape == (1, *GRID.seg_shape)
    same = score_mask(mask, np.full((5, width), 10.0, np.float32), GRID, chunk=2)
    assert same["miou"] == pytest.approx(1.0)
    half = score_mask(mask, np.full((5, width), 5.0, np.float32), GRID)
    assert half["miou"] == pytest.approx(0.5, abs=0.01)


def test_knee_of_the_novelty_curve():
    # Novelty drops over the first two blocks and then levels out.
    assert knee_threshold([1.0, 0.3, 0.2, 0.15, 0.12, 0.1, 0.09, 0.08]) == 0.3
    assert knee_threshold([0.9, 0.6, 0.2, 0.18, 0.17, 0.16, 0.15, 0.15]) == 0.2


# ----------------------------------------------------------------------- tasks


def perfect_prediction(target: torch.Tensor) -> torch.Tensor:
    pred = target.clone()
    pred[:, 0] = torch.where(target[:, 0] > 0, 20.0, -20.0)
    return pred


def test_grid_geometry():
    assert GRID.cell(GRID.det_shape) == (20.0 / 128, 100.0 / 224)
    ranges, azimuths = GRID.centers(GRID.seg_shape)
    assert ranges[0] == pytest.approx(20.0 / 256 / 2) and ranges[-1] < 20.0
    assert azimuths[0] == pytest.approx(-50 + 100 / 224 / 2) and azimuths[-1] < 50
    np.testing.assert_allclose(azimuths, -azimuths[::-1], atol=1e-4)
    inside = GRID.contains(np.array([0.0, 19.99, 20.0, 5.0]), np.array([0.0, -50.0, 0.0, 50.0]))
    assert inside.tolist() == [True, True, False, False]


def test_detection_encoding():
    objects = np.array([[5.03, -12.3], [15.5, 30.1], [25.0, 0.0]], dtype=np.float32)
    target = encode_detections(objects, GRID)
    assert target.shape == (3, 128, 224)
    assert target[0].sum() == 2 * 9  # two objects on the grid, 3x3 positives each
    d_range, d_azimuth = GRID.cell(GRID.det_shape)
    ranges, azimuths = GRID.centers(GRID.det_shape)
    rows, cols = np.nonzero(target[0])
    # Every positive cell points at one of the objects.
    decoded = np.stack(
        [ranges[rows] + target[1, rows, cols] * d_range,
         azimuths[cols] + target[2, rows, cols] * d_azimuth], axis=1)  # fmt: skip
    error = np.abs(decoded[:, None] - objects[None, :2]).sum(-1).min(1)
    np.testing.assert_allclose(error, 0, atol=1e-4)
    assert np.abs(target[1:]).max() <= 1.5


def test_overlapping_objects_share_cells_by_distance():
    d_range, _ = GRID.cell(GRID.det_shape)
    # Object A sits at the centre of row 32, object B in row 34; their patches share row 33,
    # which is 1.0 cell from A and 0.7 cells from B.
    objects = np.array([[32.5 * d_range, 0.1], [34.2 * d_range, 0.1]], dtype=np.float32)
    target = encode_detections(objects, GRID)
    assert target[0].sum() == 5 * 3  # rows 31 .. 35, three columns
    column = int((0.1 + 50) / (100 / 224))
    np.testing.assert_allclose(target[1, 31:36, column], [1.0, 0.0, 0.7, -0.3, -1.3], atol=1e-4)
    np.testing.assert_allclose(target[1, 31:36, column], target[1, 31:36, column + 1])


def test_detection_roundtrip_and_metrics():
    rng = np.random.default_rng(0)
    meter = DetectionMeter(match_distance=0.25)
    for _ in range(20):
        n = rng.integers(0, 5)
        objects = np.stack([rng.uniform(1, 19, n), rng.uniform(-45, 45, n)], axis=1)
        # Keep objects apart so that their positive patches do not merge.
        objects = objects[np.argsort(objects[:, 0])][::2].astype(np.float32)
        target = torch.from_numpy(encode_detections(objects, GRID))[None]
        (found,) = decode_detections(perfect_prediction(target), GRID)
        assert len(found) == len(objects)
        order = np.argsort(found[:, 0])
        np.testing.assert_allclose(found[order, :2], objects, atol=2e-3)
        meter.update(found, objects)
    result = meter.compute()
    assert result["mAP"] == result["mAR"] == result["F1"] == 1.0
    assert result["ap"] == pytest.approx(1.0)
    assert result["range_error_m"] < 2e-3 and result["azimuth_error_deg"] < 2e-3


def test_wide_detection_targets():
    grid = dataclasses.replace(GRID, det_radius=(1, 22))
    objects = np.array([[5.03, -30.3], [15.5, 12.1]], dtype=np.float32)
    target = encode_detections(objects, grid)
    assert target[0].sum() == 2 * 3 * 45  # 3 range x 45 azimuth cells each
    assert np.abs(target[1:]).max() <= 1.5  # offsets in units of the patch half-size
    # A map that peaks at each object (a flat plateau would make every cell a peak).
    pred = perfect_prediction(torch.from_numpy(target)[None])
    distance = pred[:, 1].square() + pred[:, 2].square()
    pred[:, 0] = torch.where(pred[:, 0] > 0, 5.0 - distance, pred[:, 0])  # sigmoid(20) == 1.0
    (found,) = decode_detections(pred, grid)
    np.testing.assert_allclose(found[np.argsort(found[:, 0]), :2], objects, atol=2e-3)
    with pytest.raises(ValueError, match="det_radius"):
        dataclasses.replace(GRID, det_radius=(0, 1))


def test_detection_meter_counts():
    meter = DetectionMeter(match_distance=1.0, thresholds=(0.25, 0.75))
    objects = np.array([[5.0, 0.0], [10.0, 20.0]], dtype=np.float32)
    detections = np.array(
        [[5.2, 0.0, 0.9],   # true positive (0.2 m away)
         [5.1, 0.0, 0.8],   # duplicate of the same object: false positive
         [10.0, 22.0, 0.5],  # true positive (0.35 m away), below the higher threshold
         [15.0, -30.0, 0.3]],  # false positive
        dtype=np.float32)  # fmt: skip
    meter.update(detections, objects)
    meter.update(np.zeros((0, 3), np.float32), np.array([[3.0, 0.0]], np.float32))  # a miss
    result = meter.compute()
    assert result["precision"] == [pytest.approx(2 / 4), pytest.approx(1 / 2)]
    assert result["recall"] == [pytest.approx(2 / 3), pytest.approx(1 / 3)]
    m_ap, m_ar = (0.5 + 0.5) / 2, (2 / 3 + 1 / 3) / 2
    assert result["mAP"] == pytest.approx(m_ap) and result["mAR"] == pytest.approx(m_ar)
    assert result["F1"] == pytest.approx(2 * m_ap * m_ar / (m_ap + m_ar))
    assert result["range_error_m"] == pytest.approx(((0.2 + 0.0) / 2 + 0.2) / 2, abs=1e-5)
    assert result["azimuth_error_deg"] == pytest.approx(((0.0 + 2.0) / 2 + 0.0) / 2, abs=1e-5)
    # PR curve: (r, p) = (1/3, 1), (1/3, 1/2), (2/3, 2/3), (2/3, 1/2) -> AP = 1/3 + 1/3 * 2/3.
    assert result["ap"] == pytest.approx(1 / 3 + (1 / 3) * (2 / 3))


def test_nms_keeps_the_strongest_of_nearby_peaks():
    det = torch.full((1, 3, *GRID.det_shape), -20.0)
    det[0, 1:] = 0.0
    det[0, 0, 40, 100] = 3.0
    det[0, 0, 42, 100] = 2.0  # 0.31 m further: suppressed at a 0.5 m radius
    det[0, 0, 80, 30] = 1.0
    (found,) = decode_detections(det, GRID, nms_distance=0.5)
    assert len(found) == 2 and found[0, 2] > found[1, 2]
    (found,) = decode_detections(det, GRID, nms_distance=0.1)
    assert len(found) == 3


def test_freespace_mask_and_segmentation_meter():
    boundary = torch.full((2, 224), 25.0)
    boundary[0, :112] = 5.0
    boundary[1] = 0.0
    mask = freespace_mask(boundary, GRID)
    assert mask.shape == (2, 256, 224)
    assert mask[0, :, 200].all() and not mask[1].any()
    assert mask[0, :, 0].sum() == 64  # 5 m of 20 m at 256 range bins

    meter = SegmentationMeter()
    logits = torch.where(mask > 0, 5.0, -5.0)
    logits[0, :, 112:] = -5.0  # miss the fully free half of frame 0
    meter.update(logits, mask)
    result = meter.compute()
    expected = 64 * 112 / (64 * 112 + 256 * 112)
    assert result["miou"] == pytest.approx(expected)  # frame 1 is empty and undefined
    assert result["iou_global"] == pytest.approx(expected)


def test_loss_terms():
    logit, target = torch.tensor([0.0, 2.0, -1.0]), torch.tensor([1.0, 0.0, 0.0])
    p = torch.sigmoid(logit)
    expected = torch.stack(
        [-((1 - p[0]) ** 2) * p[0].log(), -(p[1] ** 2) * (1 - p[1]).log(),
         -(p[2] ** 2) * (1 - p[2]).log()])  # fmt: skip
    torch.testing.assert_close(focal_loss(logit, target), expected)

    seg_target = freespace_mask(torch.full((2, 224), 7.0), GRID)
    assert jaccard_loss(torch.where(seg_target > 0, 30.0, -30.0), seg_target).max() < 1e-6
    assert jaccard_loss(torch.where(seg_target > 0, -30.0, 30.0), seg_target).min() > 0.99


def objective_inputs(objects: list[np.ndarray], prefixes=(8, 16)) -> tuple[Frame, Maps]:
    """Targets for frames with the given objects, and noisy predictions at `prefixes`."""
    det = torch.stack([torch.from_numpy(encode_detections(o, GRID)) for o in objects])
    n = len(objects)
    frames = Frame(
        iq=torch.zeros(n, 1),
        background=torch.zeros(n, 1),
        det=det,
        boundary=torch.rand(n, 224) * 20,
        objects=torch.zeros(n, 1, 2),
        n_objects=torch.zeros(n),
        trace=torch.zeros(n),
        frame=torch.arange(n),
    )
    maps = Maps(
        det=torch.randn(n, len(prefixes), *det.shape[1:]),
        seg=torch.randn(n, len(prefixes), *GRID.seg_shape),
        prefixes=tuple(prefixes),
    )
    return frames, maps


def test_objective_matches_the_radial_loss():
    """The batch mean of the per-frame loss is RADIal's batch loss, in which the
    regression is normalised by the number of positive cells in the whole batch."""
    objects = [np.array([[5.0, 0.0], [12.0, -20.0]]), np.zeros((0, 2)), np.array([[3.0, 9.0]])]
    frames, maps = objective_inputs([o.astype(np.float32) for o in objects])
    weights = (1.0, 10.0, 100.0)
    loss, metrics = RavenObjective(GRID, weights)(frames, maps)
    assert loss.shape == (3,) and set(metrics) == {
        f"{k}/{n}" for k in ("cls", "reg", "seg") for n in (8, 16)
    }

    seg_target = freespace_mask(frames.boundary, GRID)
    positive = frames.det[:, :1]
    expected = 0.0
    for length in (8, 16):
        det, seg = maps.at(length)
        classification = focal_loss(det[:, 0], frames.det[:, 0]).sum(dim=(1, 2)).mean()
        regression = F.smooth_l1_loss(det[:, 1:] * positive, frames.det[:, 1:], reduction="sum")
        regression = regression / positive.sum()
        prob = torch.sigmoid(seg)
        intersection = (prob * seg_target).sum(dim=(1, 2))
        union = prob.sum(dim=(1, 2)) + seg_target.sum(dim=(1, 2)) - intersection
        segmentation = (1 - (intersection + 1) / (union + 1)).mean()
        expected = expected + weights[0] * classification + weights[1] * regression
        expected = expected + weights[2] * segmentation
        assert metrics[f"reg/{length}"].mean().item() == pytest.approx(regression.item(), rel=1e-5)
    assert loss.mean().item() == pytest.approx(expected.item(), rel=1e-5)
    # The frame without objects has no regression term.
    assert metrics["reg/8"][1] == 0

    # Perfect detection maps: no classification or regression loss.
    perfect = perfect_prediction(frames.det)
    maps = Maps(det=perfect[:, None], seg=maps.seg[:, :1], prefixes=(16,))
    _, metrics = RavenObjective(GRID)(frames, maps)
    assert metrics["cls/16"].max() < 1e-6 and metrics["reg/16"].max() == 0
    images = RavenObjective(GRID, vis_config={"cols": 2, "width": 32, "height": 40}).visualizations(
        frames, maps
    )
    assert images["freespace"].shape == (2 * 2 * 40, 2 * 32, 3)  # two rows of target + prediction
    assert images["objectness"].dtype == np.uint8
    maps.seg[0, 0] = torch.nan
    with pytest.raises(FloatingPointError):
        RavenObjective(GRID)(frames, maps)


def test_learning_rate_schedule():
    from raven.run import optimizer

    lr, final, steps, warmup = 1e-4, 1e-5, 100, 10
    parameter = torch.nn.Parameter(torch.zeros(1))
    adam = optimizer([parameter], lr, 5e-6, steps, warmup, final)
    seen = []
    for _ in range(steps):
        parameter.grad = torch.ones(1)
        adam.step()
        seen.append(adam.param_groups[0]["lr"])

    def reference(step: int) -> float:  # the schedule of the original training loop
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / (steps - warmup)
        return final + 0.5 * (lr - final) * (1 + math.cos(math.pi * progress))

    np.testing.assert_allclose(seen, [reference(s) for s in range(steps)], rtol=1e-12)
    # The step count is saved with the optimizer.
    resumed = optimizer([parameter], lr, 5e-6, steps, warmup, final)
    resumed.load_state_dict(adam.state_dict())
    parameter.grad = torch.ones(1)
    resumed.step()
    assert resumed.param_groups[0]["step"] == steps


def test_lightning_module_validates_whole_splits(tmp_path):
    import lightning
    from abstract_dataloader.ext.torch import Collate, Pipeline

    from raven.run import RavenModule, optimizer

    grid = PolarGrid(20.0, 100.0, TINY.det_shape, TINY.seg_shape)
    module = RavenModule(
        Raven(TINY),
        RavenObjective(grid),
        lambda p: optimizer(p, 1e-3, 0.0, 4, 2, 1e-4),
        Pipeline(collate=Collate(mode="concat")),
        val_prefixes=(8, 16),
    )
    frames = [tiny_batch(1) for _ in range(6)]
    batches = torch.utils.data.DataLoader(
        frames, batch_size=2, collate_fn=module.transforms.collate
    )
    trainer = lightning.Trainer(
        accelerator="cpu", max_steps=4, val_check_interval=2, check_val_every_n_epoch=None,
        num_sanity_val_steps=0, logger=False, enable_checkpointing=False,
        enable_progress_bar=False, default_root_dir=tmp_path,
    )  # fmt: skip
    trainer.fit(module, batches, batches)
    logged = trainer.callback_metrics
    for name in ("miou", "F1", "mAP", "mAR"):
        assert {f"{name}/8/val", f"{name}/16/val"} <= set(logged)
    assert logged["score/val"] == pytest.approx(float(logged["miou/16/val"] + logged["F1/16/val"]))
    assert {"loss/train_epoch", "grad_norm/train", "cls/8/val", "seg/16/val"} <= set(logged)
    assert trainer.optimizers[0].param_groups[0]["step"] == 3  # four steps, counted from 0
