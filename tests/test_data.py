"""Tests of the Tartan* frame and label code.

The first group runs on synthetic data. The second reads the dataset and is
skipped where it is not mounted (``pytest -m "not tartanstar"`` deselects it).
"""

import os

import numpy as np
import pytest
import yaml

from raven.data import (
    SPLITS,
    LabelConfig,
    RadarStream,
    ToFrame,
    TraceLabeler,
    as_frames,
    boundaries,
    dataset,
    freespace_boundary,
    increasing,
    load_splits,
    locate_objects,
    prepare_labels,
    radar,
    reconstruct_clock,
    trace_categories,
)
from raven.tasks import PolarGrid

GRID = PolarGrid(range_max=20.42, azimuth_fov=100.0, det_shape=(128, 224), seg_shape=(256, 224))
CFG = LabelConfig()
PERIOD = 0.625e-3
ROOT = "/data1/projects/tartanstar/extracted"
TRACE = "2026-10-29-07-49-02"


# ------------------------------------------------------------------ radar clock


def synthetic_stream(n: int = 24_000, seed: int = 0):
    """Arrival times of a stream with clock drift, queueing delays and lost loops.

    Returns the arrival times, the true acquisition times and the number of
    loops lost before each loop. Each loss follows a host stall: the eight
    loops ahead of it are queued and delivered together once the stall ends.
    """
    rng = np.random.default_rng(seed)
    lost = np.zeros(n, dtype=np.int64)
    events = {4_000: 1, 9_000: 5, 15_000: 40, 20_000: 2}
    for index, count in events.items():
        lost[index:] += count
    acquired = 1.7e9 + PERIOD * (1 + 30e-6) * (np.arange(n) + lost)
    arrival = acquired + rng.exponential(0.5e-3, n)
    for index, count in events.items():
        arrival[index - 8 : index] = acquired[index - 1] + count * PERIOD + 1e-5 * np.arange(8)
    return np.maximum.accumulate(arrival), acquired, lost, events


def test_reconstructed_clock_follows_the_acquisition_times():
    arrival, acquired, lost, events = synthetic_stream()
    times, slip = reconstruct_clock(arrival, PERIOD)
    # Loops queued behind a stall, and the last second of the stream, have no
    # promptly delivered successor to take the time from.
    queued = np.zeros(len(arrival), dtype=bool)
    for index in events:
        queued[index - 8 : index] = True
    queued[-1600:] = True
    # The estimate carries the (unknown, here ~10 us) minimum transport delay.
    error = (times - acquired)[~queued]
    assert error.min() > -2e-5
    assert np.percentile(error, 99) < 1e-4
    # Arrival times themselves are far worse.
    assert np.percentile(arrival - acquired, 99) > 2e-3
    # Over the span of a frame, the staircase counts the lost loops. (Loops just
    # ahead of a loss have few prompt successors, so the estimate is noisier there.)
    near_loss = np.zeros(len(arrival), dtype=bool)
    for index in events:
        near_loss[index - 64 : index] = True
    for start in range(0, len(arrival) - 1600 - 288, 97):
        stop = start + 288
        if not (near_loss[start] or near_loss[stop]):
            assert abs((slip[stop] - slip[start]) - (lost[stop] - lost[start])) < 0.3


def fake_radar(tmp_path, arrival: np.ndarray, complete: np.ndarray | None = None) -> RadarStream:
    """A radar directory holding metadata only (the modulation of Tartan*)."""
    modulation = {
        "frequency": 77.0,
        "idle_time": 20.0,
        "adc_start_time": 3.0,
        "ramp_end_time": 136.25,
        "tx_start_time": 1.0,
        "freq_slope": 29.35,
        "sample_rate": 4000,
        "frame_period": PERIOD * 1e3,
    }
    meta = {
        "n_tx": 3,
        "n_rx": 4,
        "n_fast": 1024,
        "n_slow": 1,
        "codec": {"iqz_chirps": 64},
        "modulation": modulation,
    }
    (tmp_path / "meta.yaml").write_text(yaml.safe_dump(meta))
    complete = np.ones(len(arrival), dtype=bool) if complete is None else complete
    offset = np.arange(len(arrival) // 64 + 2, dtype=np.uint64)
    np.savez(tmp_path / "meta.npz", ts=arrival, complete=complete, offset=offset)
    return RadarStream(str(tmp_path))


def test_windows_never_span_lost_loops(tmp_path):
    arrival, acquired, lost, events = synthetic_stream()
    stream = fake_radar(tmp_path, arrival)
    accepted = 0
    for centre in np.arange(acquired[400], acquired[-400], 0.0371):
        start = stream.window(centre, 256)
        if start is None:
            continue
        accepted += 1
        assert lost[start + 255] == lost[start], "window contains a gap"
        assert abs(acquired[start + 128] - centre) < 2 * PERIOD
    # Every loss is avoided, and little else: 4 losses, windows of 256 + 32 guard loops.
    candidates = len(np.arange(acquired[400], acquired[-400], 0.0371))
    assert accepted > candidates * (1 - 4 * (256 + 32 + 60) / len(arrival)) - 2
    for index in events:
        assert stream.window(acquired[index], 256) is None


def test_windows_need_complete_data_inside_the_recording(tmp_path):
    arrival, acquired, _, _ = synthetic_stream()
    complete = np.ones(len(arrival), dtype=bool)
    complete[12_000] = False
    stream = fake_radar(tmp_path, arrival, complete)
    assert stream.window(acquired[12_050], 256) is None
    assert stream.window(acquired[12_000 + 200], 256) is not None
    assert stream.window(acquired[60], 256) is None
    assert stream.window(acquired[-60], 256) is None


def test_background_is_the_static_part_of_the_signal(tmp_path, monkeypatch):
    """Leakage is recovered under noise, a moving scene and a stretch of standing still."""
    rng = np.random.default_rng(0)
    n_blocks = 40
    stream = fake_radar(tmp_path, PERIOD * np.arange(n_blocks * 64, dtype=np.float64))
    leakage = rng.normal(0, 300, (12, 512, 2))
    scene = rng.normal(0, 200, (12, 512, 2))

    def read(self, start: int, n_chirps: int) -> np.ndarray:
        block = start // 64
        loops = leakage + rng.normal(0, 30, (n_chirps, 12, 512, 2))
        if block < 12:  # the rig stands still: the scene is the same in every loop
            loops = loops + scene
        else:  # the rig moves: the phase of the scene turns from loop to loop
            phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (n_chirps, 1, 1)))
            turned = (scene[..., 0] + 1j * scene[..., 1]) * phase
            loops = loops + np.stack([turned.real, turned.imag], axis=-1)
        return loops.round().astype(np.int16)

    monkeypatch.setattr(RadarStream, "read", read)
    background = stream.background(n_blocks)
    assert background.shape == (12, 512, 2) and background.dtype == np.float32
    # A moving scene leaves 200 / sqrt(64) = 25 in a block average; the median over
    # blocks stays within that, although the scene stood still in 12 blocks of 40.
    error = np.sqrt(np.mean((background - leakage) ** 2))
    assert error < 25
    # A plain average would keep 12/40 of the standing scene: an error of 60.
    average = np.mean([read(stream, b * 64, 64).mean(axis=0) for b in range(n_blocks)], axis=0)
    assert np.sqrt(np.mean((average - leakage) ** 2)) > 2 * error


def test_repeated_trajectory_times_are_dropped():
    times = np.array([0.0, 0.01, 0.02, 0.02, 0.03, 0.025, 0.04])
    keep = increasing(times)
    np.testing.assert_array_equal(keep, [1, 1, 1, 0, 1, 0, 1])
    assert np.all(np.diff(times[keep]) > 0)


# ------------------------------------------------------------------ label geometry


def ground(slope: float = 0.0, height: float = -1.1) -> np.ndarray:
    """A dense fan of ground points in the levelled radar frame."""
    rng, azimuth = np.meshgrid(np.arange(0.5, 20.4, 0.04), np.radians(np.arange(-55, 55, 0.2)))
    x, y = rng * np.cos(azimuth), rng * np.sin(azimuth)
    return np.stack([x, y, height + slope * x], axis=-1).reshape(-1, 3).astype(np.float32)


def wall(x: float, y_range: tuple[float, float], z_range=(-1.1, 0.25)) -> np.ndarray:
    """A vertical wall facing the radar at forward distance `x`."""
    y, z = np.meshgrid(np.arange(*y_range, 0.02), np.arange(*z_range, 0.05))
    return np.stack([np.full_like(y, x), y, z], axis=-1).reshape(-1, 3).astype(np.float32)


def test_boundary_is_the_first_obstacle_along_each_azimuth():
    points = np.concatenate([ground(), wall(8.0, (-3.0, 3.0)), wall(12.0, (-12.0, 12.0))])
    boundary = freespace_boundary(points, GRID, CFG)
    _, azimuth = GRID.centers(GRID.seg_shape)
    near = np.abs(8.0 * np.tan(np.radians(azimuth))) < 2.8
    far = (np.abs(8.0 * np.tan(np.radians(azimuth))) > 3.2) & (np.abs(azimuth) < 45)
    np.testing.assert_allclose(boundary[near], 8.0 / np.cos(np.radians(azimuth[near])), atol=0.2)
    np.testing.assert_allclose(boundary[far], 12.0 / np.cos(np.radians(azimuth[far])), atol=0.3)


def test_open_ground_slopes_and_overhead_structure_are_free():
    for points in (
        ground(),
        ground(slope=0.15),
        ground(slope=-0.15),
        np.concatenate([ground(), wall(6.0, (-10.0, 10.0), z_range=(0.4, 1.5))]),
    ):
        np.testing.assert_allclose(freespace_boundary(points, GRID, CFG), GRID.range_max)


def test_narrow_gaps_in_an_obstacle_are_closed():
    # A 0.15 m slit (about 1 degree at 8 m) is not passable; a 3 m opening is.
    slit = np.concatenate([ground(), wall(8.0, (-6.0, -0.075)), wall(8.0, (0.075, 6.0))])
    boundary = freespace_boundary(slit, GRID, CFG)
    _, azimuth = GRID.centers(GRID.seg_shape)
    assert boundary[np.abs(azimuth) < 20].max() < 9.0
    door = np.concatenate([ground(), wall(8.0, (-6.0, -1.5)), wall(8.0, (1.5, 6.0))])
    boundary = freespace_boundary(door, GRID, CFG)
    np.testing.assert_allclose(boundary[np.abs(azimuth) < 8], GRID.range_max)
    assert boundary[(np.abs(azimuth) > 14) & (np.abs(azimuth) < 30)].max() < 9.5


def test_objects_are_located_by_their_nearest_range_cluster():
    rng = np.random.default_rng(0)

    def blob(centre, n, spread=0.15):
        return (np.asarray(centre) + spread * rng.standard_normal((n, 3))).astype(np.float32)

    points = np.concatenate(
        [
            blob([5.0, 1.0, -0.3], 120),  # a person (segment 1) ...
            blob([12.0, 2.4, -0.3], 60),  # ... and background seen around the mask
            blob([9.0, -4.0, -0.5], 300, spread=0.5),  # a vehicle (segment 2)
            blob([6.0, 0.0, -0.3], 5),  # too few points (segment 3)
            blob([4.0, -1.0, -0.3], 200),  # not an object class (segment 0)
        ]
    )
    segment = np.repeat([1, 1, 2, 3, 0], [120, 60, 300, 5, 200])
    segment_class = np.array([-1, 0, 1, 0])
    objects = locate_objects(points, segment, segment_class, GRID, CFG)
    assert [(o[2], o[4]) for o in objects] == [(0, 1), (1, 2)]
    person, vehicle = objects
    assert person[0] == pytest.approx(np.hypot(5.0, 1.0), abs=0.1)
    assert person[1] == pytest.approx(np.degrees(np.arctan2(1.0, 5.0)), abs=1.0)
    assert vehicle[0] == pytest.approx(np.hypot(9.0, 4.0), abs=0.3)
    assert vehicle[1] == pytest.approx(np.degrees(np.arctan2(-4.0, 9.0)), abs=2.0)
    assert locate_objects(points, np.zeros_like(segment), segment_class, GRID, CFG) == []


def test_categories_are_read_from_the_split_file():
    categories = trace_categories()
    with open(SPLITS) as f:
        index = yaml.safe_load(f)
    assert set(index["train"]) | set(index["test"]) <= set(categories)
    assert set(categories.values()) == {"indoor", "outdoor", "night", "offroad"}


def test_validation_traces_are_held_out_of_training():
    splits = load_splits(val_every=10)
    with open(SPLITS) as f:
        index = yaml.safe_load(f)
    assert sorted(splits["train"] + splits["val"]) == sorted(index["train"])
    assert not set(splits["val"]) & set(splits["train"])
    assert len(splits["val"]) == len(index["train"]) // 10


# ------------------------------------------------------------------ on the dataset

needs_dataset = pytest.mark.skipif(
    not os.path.isdir(os.path.join(ROOT, TRACE)), reason="Tartan* is not mounted"
)


@pytest.mark.tartanstar
@needs_dataset
def test_frames_match_the_sdk_reader():
    from tartanstar import sensors

    path = os.path.join(ROOT, TRACE, "radar")
    reference = sensors.Radar(path, window=256)[37]
    frame = as_frames(radar(path, 256)[37 * 256].iq)[0]
    assert frame.shape == (256, 12, 512, 2) and frame.dtype == np.int16
    # SDK layout: (batch, t, slow, tx, rx, fast with I/Q interleaved).
    np.testing.assert_array_equal(frame.reshape(256, 3, 4, 1024), reference.iq[0, 0])
    # A window that starts inside a compressed block.
    shifted = as_frames(radar(path, 256)[37 * 256 + 29].iq)[0]
    np.testing.assert_array_equal(shifted[: 256 - 29], frame[29:])
    np.testing.assert_array_equal(RadarStream(path).read(37 * 256 + 29, 256), shifted)


@pytest.mark.tartanstar
@needs_dataset
def test_labels_and_dataset_on_a_real_trace(tmp_path):
    labeler = TraceLabeler(os.path.join(ROOT, TRACE), GRID, CFG)
    labels = labeler.label(730)
    assert labels["boundary"].shape == (224,)
    assert CFG.min_range <= labels["boundary"].min()
    assert labels["boundary"].max() <= np.float32(GRID.range_max)
    # The frame is centred on its reference time.
    centre = labeler.radar.times[labels["radar_start"] + 128]
    assert abs(centre - labels["time"]) < 2 * labeler.radar.period
    # A parked car fills the left of this frame, 1.6 m away.
    assert len(labels["objects"]) == 1 and labels["object_class"][0] == 1
    assert labels["objects"][0, 0] == pytest.approx(1.6, abs=0.3)
    assert labels["objects"][0, 1] > 25

    sparse = LabelConfig(frame_stride=4000)
    summary = prepare_labels(ROOT, str(tmp_path), [TRACE], GRID, sparse)
    # The training split, of which only this trace has a label file.
    frames = dataset("train", GRID, 256, ROOT, str(tmp_path))
    assert len(frames.traces) == 1 and len(frames) == summary[TRACE]["labelled"] > 0
    sample = ToFrame(GRID)(frames[0])
    stored = frames.traces[0]["labels"]
    assert sample.iq.shape == (1, 256, 12, 512, 2) and sample.det.shape == (1, 3, 128, 224)
    start = stored.labels["radar_start"][0]
    np.testing.assert_array_equal(sample.iq[0], labeler.radar.read(start, 256))
    assert int(sample.n_objects[0]) == len(stored.objects(0))
    assert boundaries(frames.traces).shape == (len(frames), 224)
    np.testing.assert_array_equal(boundaries(frames.traces)[0], sample.boundary[0])
    # Most of the raw signal is the recording's static background.
    x, background = sample.iq.astype(np.float32), sample.background[:, None]
    assert background.shape == (1, 1, 12, 512, 2)
    assert np.square(x - background).mean() < 0.5 * np.square(x).mean()
    raw = dataset("train", GRID, 256, ROOT, str(tmp_path), background=False)
    assert not ToFrame(GRID)(raw[0]).background.any()
    assert len(dataset("train", GRID, 256, ROOT, str(tmp_path), samples=1)) == 1
    with pytest.raises(ValueError, match="different grid"):
        dataset("train", PolarGrid(20.0, 100.0, (128, 224), (256, 224)), 256, ROOT, str(tmp_path))
