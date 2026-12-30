"""Tartan* frames and targets for RAVEN.

Tartan* is a handheld multi-sensor dataset. Its radar, a TI AWR1843AOP with
3 TX x 4 RX antennas in TDM, is recorded as a continuous stream of chirp
loops (one chirp per TX every 0.625 ms), with no detection or free-space
annotations. This module defines what RAVEN is trained on:

**Frame.** ``n_chirps`` consecutive chirp loops centred on a reference time,
which is the timestamp of a camera frame in the middle of a lidar scan. The
12 TX-RX virtual channels take the role of the receive channels, as the paper
does for its TDM dataset: ``(n_chirps, 12, 512, 2)`` int16.

**Background.** Most of the raw signal is not scene. Every chirp loop of a
recording carries the same static waveform (TX leakage and reflections off
the rig), which outdoors holds 85-98 % of the power and differs from one
recording to the next. `RadarStream.background` estimates it per recording,
and it is subtracted from every frame before the model sees it.

**BEV frame.** Labels live on a `PolarGrid` centred on the radar, levelled
with gravity and sharing the radar's heading at the reference time. The
lidar scan is deskewed to that instant with the dataset's trajectory.

**Free space** (segmentation). Lidar points below a height cap are binned on
a polar grid; points standing ``obstacle_height`` above the lowest point
nearby are elevated, and cells that gather ``obstacle_points`` of them are
obstacles. Free space reaches, along each azimuth, up to the first obstacle.
The test is local and needs no ground-plane estimate, so it holds on slopes
and rough terrain, and the label reduces to one boundary range per azimuth
bin.

**Objects** (detection). The dataset's camera panoptic segmentation supplies
instances of people and vehicles. The lidar points that project into an
instance mask locate it: the nearest well-supported range cluster is taken as
the object (rejecting background seen through or around the mask) and its
centroid becomes the object centre.

`prepare_labels` writes one small ``.npz`` per trace. `dataset` serves the
frames as an `abstract_dataloader` dataset of `tartanstar.Trace` objects, each
pairing the SDK's radar sensor with a `Labels` sensor over the label file;
`ToFrame` turns their samples into a `raven.tasks.Frame`.
"""

import dataclasses
import json
import os
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from multiprocessing import Pool

import cv2
import numpy as np
import tartanstar
import yaml
from abstract_dataloader import abstract, generic, spec
from abstract_dataloader.ext.sample import SampledDataset
from scipy.ndimage import maximum_filter1d, minimum_filter, minimum_filter1d, uniform_filter
from scipy.spatial.transform import Rotation, Slerp
from tartanstar import sensors
from tartanstar.transforms import LidarXYZLut
from tartanstar.types._utils import unbatch
from tartanstar.utils import classes as taxonomy
from tartanstar.utils.extrinsics import Extrinsics

from .tasks import Frame, PolarGrid, _tuples, encode_detections

SPLITS = os.path.join(os.path.dirname(__file__), "..", "configs", "tartanstar_splits.yaml")
"""Tartan*'s official train/test traces, with the scene category of each."""

OBJECT_CLASSES = ("person", "vehicle", "cycle", "large_vehicle")
"""Coarse Tartan* classes (`tartanstar.utils.classes.COARSE_CLASSES`) treated as objects."""


@dataclass(frozen=True)
class LabelConfig:
    """Label-generation parameters.

    Attributes:
        n_chirps: chirp loops per radar frame.
        frame_stride: label every this many lidar scans (the lidar runs at 10 Hz).
        max_sync_error: largest gap in seconds between the middle of the lidar
            scan and the camera frame that sets the reference time.
        max_tilt: frames in which the rig leans more than this many degrees
            from upright (pitch and roll combined) are skipped.
        min_range: lidar points nearer than this (metres) are discarded.
        height_cap: points more than this many metres above the radar are
            overhead structure and do not block free space.
        obstacle_cell: radial size in metres of the cells of the obstacle test.
        obstacle_height: height in metres above the local ground from which a
            point counts as elevated.
        obstacle_points: minimum number of elevated lidar points around an
            obstacle cell.
        boundary_opening: free-space slivers narrower than this many azimuth
            bins are closed.
        object_min_score: minimum panoptic confidence of an instance.
        object_min_points: minimum lidar points on an object.
        object_min_range: objects nearer than this (metres) are not labelled.
        object_support: fraction of an instance's lidar points that its range
            cluster must contain.
        object_depth: radial depth in metres of the range cluster, per class.
        background_blocks: blocks of chirp loops, spread evenly over the
            recording, from which its static background is estimated.
    """

    n_chirps: int = 256
    frame_stride: int = 5
    max_sync_error: float = 0.02
    max_tilt: float = 20.0
    min_range: float = 0.5
    height_cap: float = 0.3
    obstacle_cell: float = 0.16
    obstacle_height: float = 0.25
    obstacle_points: int = 3
    boundary_opening: int = 5
    object_min_score: float = 0.5
    object_min_points: int = 10
    object_min_range: float = 1.0
    object_support: float = 0.3
    object_depth: tuple[float, ...] = (1.0, 3.0, 1.5, 5.0)
    background_blocks: int = 256

    def __post_init__(self) -> None:
        _tuples(self)


# ------------------------------------------------------------------ radar frames


def reconstruct_clock(
    arrival: np.ndarray, period: float, horizon: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Acquisition times of a chirp-loop stream from its host arrival times.

    The radar samples loops every `period` seconds on its own clock, but the
    stream only records when each loop reached the host. Loops reach the host
    late by a varying queueing delay (typically under a millisecond, tens of
    milliseconds when the host stalls) and never early; and when the host
    stalls for long, whole loops are lost without any marker in the data.

    Let ``r[i] = arrival[i] - period * i``. Without delays, ``r`` is a
    staircase that rises by one period per lost loop (plus a slow drift
    between the two clocks). Delays only ever add to it, so the staircase is
    recovered as the minimum of ``r`` over the loops that *follow* within
    `horizon` seconds: later loops cannot have been acquired earlier.

    Args:
        arrival: host timestamp of every loop in seconds, ``(n,)``.
        period: nominal loop period in seconds.
        horizon: look-ahead of the running minimum in seconds.

    Returns:
        The acquisition time of every loop, and ``slip``, the staircase in
        units of loops: ``slip[j] - slip[i]`` is the number of loops lost
        between loops ``i`` and ``j`` (up to drift and noise well below one).
        Within the last `horizon` seconds of the stream fewer loops follow,
        and both degrade gracefully towards the raw arrival times.
    """
    residual = arrival - arrival[0] - period * np.arange(len(arrival))
    size = int(round(horizon / period)) | 1
    staircase = minimum_filter1d(residual, size=size, mode="nearest", origin=-(size // 2))
    times = arrival[0] + period * np.arange(len(arrival)) + staircase
    return np.maximum.accumulate(times), staircase / period


def radar(path: str, n_chirps: int) -> sensors.Radar:
    """The SDK's radar sensor of a trace, with samples of `n_chirps` loops.

    Sample ``i`` holds loops ``i .. i + n_chirps - 1`` (`as_frames` reshapes
    it); Tartan*'s radar streams one chirp loop per SDK frame.
    """
    sensor = sensors.Radar(path, past=0, future=n_chirps - 1)
    if sensor.metadata.modulation.shape[0] != 1:
        raise ValueError("expected a continuous chirp stream (n_slow = 1)")
    return sensor


def as_frames(iq: np.ndarray) -> np.ndarray:
    """SDK radar samples ``(batch, loops, 1, tx, rx, 2 * samples)`` int16 as
    ``(batch, loops, tx * rx, samples, 2)``: TX-major virtual channels, I/Q last."""
    batch, loops, _, n_tx, n_rx, n_fast = iq.shape
    return iq.reshape(batch, loops, n_tx * n_rx, n_fast // 2, 2)


class RadarStream:
    """Timing and static background of a trace's chirp-loop stream (for labels).

    Args:
        path: the ``radar`` directory of a trace.
    """

    def __init__(self, path: str) -> None:
        self.path, self._readers = path, {1: radar(path, 1)}
        with open(os.path.join(path, "meta.yaml")) as f:
            self.blob_loops = yaml.safe_load(f)["codec"]["iqz_chirps"]  # loops per stored block
        self.period = float(self._readers[1].metadata.modulation.frame_period[0]) * 1e-3

    @cached_property
    def _timing(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Acquisition time, loss staircase and completeness of every loop.

        Only needed to place windows, so it is computed on first use.
        """
        meta = self._readers[1].metadata
        return *reconstruct_clock(meta.timestamps, self.period), meta.complete

    @property
    def times(self) -> np.ndarray:
        """Acquisition time of every loop in unix epoch seconds."""
        return self._timing[0]

    def window(self, time: float, n_chirps: int, guard: int = 32) -> int | None:
        """First loop of the `n_chirps` window centred on `time`.

        Args:
            time: centre of the window in unix epoch seconds.
            n_chirps: number of loops.
            guard: loops before the window that must also be free of losses.
                Loops queued behind a host stall carry late arrival times, so
                a loss right at the start of a window only shows when
                compared with loops ahead of the stall.

        Returns:
            The start index, or ``None`` if the window leaves the recording,
            contains zero-filled data, or spans lost loops (so that its loops
            are evenly spaced in time).
        """
        times, slip, complete = self._timing
        start = int(np.searchsorted(times, time - n_chirps / 2 * self.period))
        stop = start + n_chirps
        if start < guard or stop >= len(times) or not complete[start:stop].all():
            return None
        if slip[stop - 1] - slip[start - guard] > 0.4:
            return None
        return start

    def background(self, n_blocks: int) -> np.ndarray:
        """Static part of the signal: what every chirp loop of the recording shares.

        The returns of the scene change phase with every few millimetres of
        motion and cancel in an average. TX leakage and reflections off the
        rig itself do not, and are what is left. Each of `n_blocks` blocks of
        loops, spread evenly over the recording, is averaged, and the median
        of the block averages is taken sample by sample: while the rig stands
        still the scene does not cancel within a block, and the median keeps
        such stretches out of the estimate where a mean would not.

        Returns:
            ``(n_tx * n_rx, samples, 2)`` float32.
        """
        complete = self._timing[2]
        last = len(complete) // self.blob_loops - 1
        averages = []
        for block in np.unique(np.linspace(0, last, n_blocks).astype(np.int64)):
            start = int(block) * self.blob_loops
            if complete[start : start + self.blob_loops].all():
                averages.append(self.read(start, self.blob_loops).mean(axis=0, dtype=np.float64))
        if not averages:
            raise ValueError(f"no complete block of chirp loops in {self.path}")
        return np.median(averages, axis=0).astype(np.float32)

    def read(self, start: int, n_chirps: int) -> np.ndarray:
        """Read loops ``start .. start + n_chirps - 1`` as ``(n_chirps, tx * rx, samples, 2)``."""
        if n_chirps not in self._readers:
            self._readers[n_chirps] = radar(self.path, n_chirps)
        return as_frames(self._readers[n_chirps][int(start)].iq)[0]


# ------------------------------------------------------------------ label geometry


def freespace_boundary(points: np.ndarray, grid: PolarGrid, cfg: LabelConfig) -> np.ndarray:
    """Range of the first obstacle along each azimuth bin.

    The points below the height cap are binned on a polar grid (cells of
    ``obstacle_cell`` metres by one azimuth bin). A point is *elevated* if it
    lies at least ``obstacle_height`` above the lowest point within one cell
    of its own; this is a local test, so slopes and steps in the terrain do
    not need a ground model. A cell is an obstacle if it and its neighbours
    (one more cell in range, one bin either side in azimuth; lidar returns
    are too sparse at long range to decide on a single cell) hold at least
    ``obstacle_points`` elevated points. The boundary is the range of the
    nearest elevated point of the first obstacle along each azimuth, after
    removing slivers of free space narrower than ``boundary_opening`` bins.

    Args:
        points: lidar points ``(n, 3)`` in the levelled radar frame
            (forward, left, up).
        grid: the BEV grid.
        cfg: label parameters.

    Returns:
        ``(W,)`` float32 ranges in metres; ``grid.range_max`` where no
        obstacle is seen.
    """
    shape = (int(np.ceil(grid.range_max / cfg.obstacle_cell)), grid.seg_shape[1])
    rng = np.hypot(points[:, 0], points[:, 1])
    azimuth = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    keep = (rng >= cfg.min_range) & grid.contains(rng, azimuth) & (points[:, 2] <= cfg.height_cap)
    rng, azimuth, height = rng[keep], azimuth[keep], points[keep, 2]
    column = ((azimuth + grid.azimuth_fov / 2) * (shape[1] / grid.azimuth_fov)).astype(np.int64)
    cell = (rng / cfg.obstacle_cell).astype(np.int64) * shape[1] + column.clip(0, shape[1] - 1)

    lowest = np.full(shape[0] * shape[1], np.inf, dtype=np.float32)
    np.minimum.at(lowest, cell, height)
    ground = minimum_filter(lowest.reshape(shape), size=3, mode="constant", cval=np.inf)
    elevated = height - ground.reshape(-1)[cell] >= cfg.obstacle_height

    count = np.bincount(cell[elevated], minlength=lowest.size).reshape(shape).astype(np.float32)
    nearest = np.full(lowest.size, np.inf, dtype=np.float32)
    np.minimum.at(nearest, cell[elevated], rng[elevated])
    # Window over cells (i, i + 1) in range and (j - 1, j, j + 1) in azimuth.
    window = dict(size=(2, 3), origin=(-1, 0), mode="constant")
    obstacle = uniform_filter(count, cval=0.0, **window) * 6 >= cfg.obstacle_points - 0.5
    nearest = minimum_filter(nearest.reshape(shape), cval=np.inf, **window)

    first = obstacle.argmax(axis=0)
    boundary = nearest[first, np.arange(shape[1])]
    boundary = np.where(obstacle.any(axis=0), boundary, grid.range_max).astype(np.float32)
    # Morphological opening along azimuth: drop slivers of free space narrower
    # than `boundary_opening` bins, which are rays slipping through an obstacle
    # (glass, gaps between returns) rather than passable openings.
    eroded = minimum_filter1d(boundary, size=cfg.boundary_opening, mode="nearest")
    return maximum_filter1d(eroded, size=cfg.boundary_opening, mode="nearest")


def locate_objects(
    points: np.ndarray,
    segment: np.ndarray,
    segment_class: np.ndarray,
    grid: PolarGrid,
    cfg: LabelConfig,
) -> list[tuple[float, float, int, int, int]]:
    """Object centres from the lidar points that fall on instance masks.

    For each instance, the points are sorted by range and the nearest window
    of the class's depth that holds at least ``object_support`` of them (and
    ``object_min_points``) is taken as the object; farther points are
    background. The centre is the centroid of that window.

    Args:
        points: lidar points ``(n, 3)`` in the levelled radar frame.
        segment: panoptic segment id under each point, ``(n,)``.
        segment_class: object class per segment id, ``-1`` for segments that
            are not objects.
        grid: the BEV grid.
        cfg: label parameters.

    Returns:
        ``(range, azimuth, class, n_points, segment id)`` per object.
    """
    objects = []
    on_object = segment_class[segment] >= 0
    if not on_object.any():
        return objects
    points, segment = points[on_object], segment[on_object]
    order = np.argsort(segment, kind="stable")
    points, segment = points[order], segment[order]
    ids, starts = np.unique(segment, return_index=True)
    for seg_id, group in zip(ids, np.split(points, starts[1:]), strict=True):
        cls = int(segment_class[seg_id])
        distance = np.linalg.norm(group, axis=1)
        nearest_first = np.argsort(distance)
        distance, group = distance[nearest_first], group[nearest_first]
        # Number of points within the class depth behind each point.
        inside = np.searchsorted(distance, distance + cfg.object_depth[cls], side="right")
        support = inside - np.arange(len(distance))
        needed = max(cfg.object_min_points, cfg.object_support * len(distance))
        candidates = np.nonzero(support >= needed)[0]
        if len(candidates) == 0:
            continue
        start = candidates[0]
        centre = group[start : inside[start]].mean(axis=0)
        rng = float(np.hypot(centre[0], centre[1]))
        azimuth = float(np.degrees(np.arctan2(centre[1], centre[0])))
        if rng >= cfg.object_min_range and grid.contains(np.float32(rng), np.float32(azimuth)):
            objects.append((rng, azimuth, cls, int(support[start]), int(seg_id)))
    return objects


def increasing(times: np.ndarray) -> np.ndarray:
    """Mask keeping the samples whose time exceeds every earlier one.

    Trajectories occasionally repeat a timestamp (one in 219,236 poses of
    ``2026-10-11-21-22-03``, with an identical pose), which interpolation
    does not accept.
    """
    keep = np.ones(len(times), dtype=bool)
    keep[1:] = times[1:] > np.maximum.accumulate(times)[:-1]
    return keep


class TraceLabeler:
    """Generates the RAVEN targets of one trace.

    Args:
        path: trace directory, with ``radar``, ``lidar``, ``_panoptic``,
            ``_trajectory`` and ``rgb`` (for the stereo calibration).
        grid: the BEV grid.
        cfg: label parameters.
    """

    def __init__(self, path: str, grid: PolarGrid, cfg: LabelConfig) -> None:
        self.grid, self.cfg = grid, cfg
        self.radar = RadarStream(os.path.join(path, "radar"))
        self.lidar = sensors.LidarDepth(os.path.join(path, "lidar"))
        self.panoptic = sensors.Panoptic(os.path.join(path, "_panoptic"))
        self.lut = LidarXYZLut.from_intrinsics(self.lidar.metadata.intrinsics)

        odometry = np.load(os.path.join(path, "_trajectory", "odometry.npz"))
        keep = increasing(odometry["timestamps"])
        self.pose_time = odometry["timestamps"][keep].astype(np.float64)
        self.position = odometry["pos"][keep].astype(np.float64)
        self.rotation = Slerp(
            self.pose_time, Rotation.from_quat(odometry["rot"][keep], scalar_first=True)
        )
        imu_only = np.load(os.path.join(path, "_trajectory", "meta.npz"))["imu_only"][keep]
        # Times at which the trajectory is not backed by lidar odometry.
        self.unreliable = self.pose_time[imu_only]

        rig = Extrinsics()
        self.lidar_to_base = rig.get_transform("os_dome_lidar", "base_link").astype(np.float64)
        self.radar_in_base = rig.translation("xwr", "base_link").astype(np.float64)
        if not np.allclose(rig.rotation("xwr", "base_link"), np.eye(3), atol=1e-6):
            raise ValueError("the radar frame is expected to be parallel to base_link")
        # Camera of the panoptic labels: the left camera after stereo rectification.
        stereo = sensors.StereoH265(os.path.join(path, "rgb")).metadata.intrinsics
        base_to_camera = rig.get_transform("base_link", "zed_left_camera_frame_optical")
        self.base_to_camera = base_to_camera.astype(np.float64)
        self.base_to_camera[:3] = _rectification(stereo) @ self.base_to_camera[:3]
        self.camera_matrix = unbatch(self.panoptic.metadata.intrinsics.camera_matrix)
        self.image_size = self.panoptic.metadata.intrinsics.size

        coarse = taxonomy.classmap()  # panoptic class id -> coarse class id
        wanted = {taxonomy.COARSE_CLASSES.index(name): i for i, name in enumerate(OBJECT_CLASSES)}
        self.object_class = np.full(256, -1, dtype=np.int64)
        for class_id, coarse_id in enumerate(coarse):
            self.object_class[class_id] = wanted.get(int(coarse_id), -1)

    def _pose(self, times: np.ndarray) -> tuple[Rotation, np.ndarray]:
        """Rotation (base to world) and position of ``base_link`` at `times`."""
        position = np.stack(
            [np.interp(times, self.pose_time, self.position[:, k]) for k in range(3)], axis=-1
        )
        return self.rotation(times), position

    def label(self, scan: int) -> dict | str:
        """Label the frame anchored on lidar scan `scan`.

        Returns:
            The frame's labels, or the reason it cannot be labelled.
        """
        cfg, pan = self.cfg, self.panoptic.metadata
        lidar = self.lidar[scan]
        columns = lidar.tcol[0, 0].copy()
        received = columns > 0
        if not received.any():
            return "empty lidar scan"
        middle = 0.5 * (columns[received].min() + columns[received].max())
        columns[~received] = middle  # dropped columns hold no points; any valid time will do

        camera = int(np.abs(pan.timestamps - middle).argmin())
        time = float(pan.timestamps[camera])
        if abs(time - middle) > cfg.max_sync_error:
            return "no camera frame"
        if not pan.valid[camera] or pan.offsets[camera] == pan.offsets[camera + 1]:
            return "no panoptic labels"
        start = self.radar.window(time, cfg.n_chirps)
        if start is None:
            return "no radar window"
        first, last = min(columns.min(), time), max(columns.max(), time)
        if first < self.pose_time[0] or last > self.pose_time[-1]:
            return "no trajectory"
        if np.any((self.unreliable >= first - 0.05) & (self.unreliable <= last + 0.05)):
            return "trajectory without lidar"

        # Deskew: each lidar column is moved from the pose at its own
        # timestamp to the rig pose at the reference time.
        rot_ref, pos_ref = self._pose(np.array([time]))
        rot_col, pos_col = self._pose(columns)
        to_ref = rot_ref.inv().as_matrix()[0]
        spin = to_ref @ rot_col.as_matrix() @ self.lidar_to_base[:3, :3]
        shift = (rot_col.apply(self.lidar_to_base[:3, 3]) + pos_col - pos_ref) @ to_ref.T
        raw = lidar.rng[0, 0]
        xyz = self.lut.compute_xyz(raw).astype(np.float64)
        valid = raw > 0
        in_base = (np.einsum("kij,bkj->bki", spin, xyz) + shift)[valid]

        # Level with gravity, keeping the heading of the radar boresight.
        to_world = rot_ref.as_matrix()[0]
        if np.degrees(np.arccos(np.clip(to_world[2, 2], -1, 1))) > cfg.max_tilt:
            return "tilted"
        heading = Rotation.from_euler("z", np.arctan2(to_world[1, 0], to_world[0, 0]))
        level = heading.inv().as_matrix() @ to_world
        levelled = ((in_base - self.radar_in_base) @ level.T).astype(np.float32)
        boundary = freespace_boundary(levelled, self.grid, cfg)

        # Objects: look up the panoptic segment under every lidar point.
        sample = self.panoptic[camera]
        in_camera = in_base @ self.base_to_camera[:3, :3].T + self.base_to_camera[:3, 3]
        ahead = in_camera[:, 2] > 0.1
        pixel = in_camera[ahead, :2] / in_camera[ahead, 2:] * np.diag(self.camera_matrix)[:2]
        pixel = np.round(pixel + self.camera_matrix[:2, 2]).astype(np.int64)
        height, width = self.image_size
        visible = (pixel >= 0).all(axis=1) & (pixel[:, 0] < width) & (pixel[:, 1] < height)
        pixel = pixel[visible]
        segment = sample.segments[0, 0][pixel[:, 1], pixel[:, 0]].astype(np.int64)
        n_segments = int(sample.n_segments[0, 0])
        segment_class = self.object_class[sample.classes[0, 0, :n_segments]].copy()
        segment_class[sample.scores[0, 0, :n_segments] < 255 * cfg.object_min_score] = -1
        objects = locate_objects(levelled[ahead][visible], segment, segment_class, self.grid, cfg)
        tracks = sample.track_ids[0, 0]
        return {
            "time": time,
            "scan": scan,
            "camera": camera,
            "radar_start": start,
            "boundary": boundary,
            "objects": np.array([o[:2] for o in objects], dtype=np.float32).reshape(-1, 2),
            "object_class": np.array([o[2] for o in objects], dtype=np.uint8),
            "object_points": np.array([o[3] for o in objects], dtype=np.uint32),
            "object_track": np.array([tracks[o[4]] for o in objects], dtype=np.uint32),
        }

    def label_all(self) -> tuple[dict[str, np.ndarray], Counter]:
        """Label every ``frame_stride``-th lidar scan of the trace.

        Returns:
            The stacked labels (objects are concatenated, with
            ``object_offset`` marking each frame's slice; ``background`` is
            the recording's static radar signal) and a tally of labelled and
            skipped frames.
        """
        frames, tally = [], Counter()
        for scan in range(0, len(self.lidar.metadata.timestamps) - 1, self.cfg.frame_stride):
            result = self.label(scan)
            if isinstance(result, str):
                tally[result] += 1
            else:
                tally["labelled"] += 1
                frames.append(result)
        counts = [len(f["objects"]) for f in frames]
        labels = {
            "time": np.array([f["time"] for f in frames], dtype=np.float64),
            "scan": np.array([f["scan"] for f in frames], dtype=np.int32),
            "camera": np.array([f["camera"] for f in frames], dtype=np.int32),
            "radar_start": np.array([f["radar_start"] for f in frames], dtype=np.int64),
            "boundary": np.stack([f["boundary"] for f in frames]).astype(np.float32)
            if frames
            else np.zeros((0, self.grid.seg_shape[1]), np.float32),
            "object_offset": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            "background": self.radar.background(self.cfg.background_blocks),
        }
        for key, dtype, tail in (
            ("objects", np.float32, (2,)),
            ("object_class", np.uint8, ()),
            ("object_points", np.uint32, ()),
            ("object_track", np.uint32, ()),
        ):
            parts = [f[key] for f in frames]
            labels[key] = np.concatenate(parts) if parts else np.zeros((0, *tail), dtype)
        return labels, tally


def _rectification(stereo) -> np.ndarray:
    """Rotation from the left camera's optical frame to its rectified frame.

    The panoptic labels are computed on rectified images; this reproduces the
    rotation `tartanstar.transforms.StereoRectify` applies to the left camera.
    """
    angle = {k: float(unbatch(getattr(stereo, k))) for k in ("rx", "cv", "rz")}
    relative = (
        Rotation.from_euler("z", angle["rz"])
        * Rotation.from_euler("x", angle["rx"])
        * Rotation.from_euler("y", angle["cv"])
    ).as_matrix()
    shift = np.array(
        [-unbatch(stereo.baseline), unbatch(stereo.ty), unbatch(stereo.tz)], dtype=np.float64
    ).reshape(3, 1)
    size = (stereo.left.size[1], stereo.left.size[0])

    def distortion(camera) -> np.ndarray:
        # `cv2.stereoRectify` has no fisheye model; the SDK then assumes a pinhole.
        if camera.dist_model == "equidistant":
            return np.zeros(4, dtype=np.float64)
        return unbatch(camera.dist_coeffs)

    rectify_left = cv2.stereoRectify(
        unbatch(stereo.left.camera_matrix),
        distortion(stereo.left),
        unbatch(stereo.right.camera_matrix),
        distortion(stereo.right),
        size,
        relative,
        shift,
        flags=cv2.CALIB_ZERO_DISPARITY,
    )[0]
    return rectify_left


# ------------------------------------------------------------------ label files


def _label_trace(job: tuple[str, str, PolarGrid, LabelConfig]) -> tuple[str, dict]:
    """Worker: label one trace and write ``<out>/<trace>.npz``."""
    trace_dir, out_path, grid, cfg = job
    name = os.path.basename(trace_dir)
    cv2.setNumThreads(1)
    try:
        labels, tally = TraceLabeler(trace_dir, grid, cfg).label_all()
    except FileNotFoundError as error:  # a sensor this trace does not have
        return name, {"skipped": f"missing {os.path.relpath(str(error.filename), trace_dir)}"}
    except Exception as error:  # reported by the caller; the other traces carry on
        return name, {"failed": repr(error)}
    meta = json.dumps({"grid": dataclasses.asdict(grid), "labels": dataclasses.asdict(cfg)})
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, meta=meta, **labels)
    os.replace(tmp, out_path)
    return name, {**tally, "objects": int(len(labels["objects"]))}


def prepare_labels(
    root: str,
    out_dir: str,
    traces: list[str],
    grid: PolarGrid,
    cfg: LabelConfig,
    workers: int = 1,
    overwrite: bool = False,
) -> dict[str, dict]:
    """Generate the label file of every trace in `traces`.

    Args:
        root: dataset directory holding the traces.
        out_dir: directory for the ``<trace>.npz`` files and ``summary.json``.
        traces: trace names.
        grid: the BEV grid.
        cfg: label parameters.
        workers: processes to use (one trace each).
        overwrite: regenerate label files that already exist.

    Returns:
        Per trace, the tally of labelled and skipped frames; or ``skipped``
        with the sensor the trace lacks; or ``failed`` with the error. Only
        labelled traces get a file, so the others are retried by the next call.
    """
    os.makedirs(out_dir, exist_ok=True)
    jobs = [
        (os.path.join(root, t), os.path.join(out_dir, f"{t}.npz"), grid, cfg)
        for t in traces
        if overwrite or not os.path.exists(os.path.join(out_dir, f"{t}.npz"))
    ]
    print(f"labelling {len(jobs)} of {len(traces)} traces with {workers} workers", flush=True)
    summary_path = os.path.join(out_dir, "summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    with Pool(workers) as pool:
        for done, (name, tally) in enumerate(pool.imap_unordered(_label_trace, jobs), start=1):
            summary[name] = tally
            print(f"[{done}/{len(jobs)}] {name}: {dict(tally)}", flush=True)
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=1, sort_keys=True)
    return summary


# ------------------------------------------------------------------ dataset


def load_splits(val_every: int = 10, path: str = SPLITS) -> dict[str, list[str]]:
    """Trace names per split.

    The file lists Tartan*'s official ``train`` and ``test`` traces (split by
    location). Every `val_every`-th training trace, in sorted order, is held
    out as ``val`` for model selection.
    """
    with open(path) as f:
        index = yaml.safe_load(f)
    train = sorted(index["train"])
    return {
        "train": [t for i, t in enumerate(train) if i % val_every != val_every - 1],
        "val": train[val_every - 1 :: val_every],
        "test": sorted(index["test"]),
    }


def trace_categories(path: str = SPLITS) -> dict[str, str]:
    """Scene category (indoor, outdoor, ...) of every trace in the split file.

    The official split file annotates each trace with a comment of the form
    ``# category | location | motion``.
    """
    with open(path) as f:
        return dict(re.findall(r'^\s*-\s*"([^"]+)"\s*#\s*(\w+)\s*\|', f.read(), flags=re.MULTILINE))


class Labels(abstract.Sensor[dict[str, np.ndarray], generic.Metadata]):
    """The label file of a trace (`prepare_labels`), as a sensor whose samples
    are its labelled frames.

    A sample holds the frame's ``boundary`` and ``objects``, the recording's
    ``background``, and the positions of the trace and the frame; ``labels``
    holds the whole file.

    Args:
        path: the label file.
        grid: the BEV grid; must be the one the labels were made for (the
            detection target's patch size is applied later and may differ).
        n_chirps: the frame length; must match the labels.
        background: hand out the recording's static signal for subtraction
            (`RadarStream.background`); zeros otherwise.
        trace: position of the trace in its dataset.
    """

    def __init__(
        self, path: str, grid: PolarGrid, n_chirps: int, background: bool = True, trace: int = 0
    ) -> None:
        self.trace = trace
        with np.load(path) as file:
            meta = json.loads(str(file["meta"]))
            self.labels = {key: file[key] for key in file.files if key != "meta"}
        if PolarGrid(**{**meta["grid"], "det_radius": grid.det_radius}) != grid:
            raise ValueError(f"{path} was generated for a different grid")
        if meta["labels"]["n_chirps"] != n_chirps:
            raise ValueError(f"{path} was generated for a different frame length")
        if not background:
            self.labels["background"] = np.zeros_like(self.labels["background"])
        name = os.path.basename(path).removesuffix(".npz")
        super().__init__(generic.Metadata(timestamps=self.labels["time"]), name)

    def objects(self, index: int) -> np.ndarray:
        """Object centres ``(n, 2)`` of frame `index`."""
        offset = self.labels["object_offset"]
        return self.labels["objects"][offset[index] : offset[index + 1]]

    def __getitem__(self, index: int | np.integer) -> dict[str, np.ndarray]:
        return {
            "trace": np.int64(self.trace),
            "frame": np.int64(index),
            "boundary": self.labels["boundary"][index],
            "objects": self.objects(index),
            "background": self.labels["background"],
        }


def dataset(
    split: str,
    grid: PolarGrid,
    n_chirps: int,
    root: str,
    labels: str,
    stride: int = 1,
    samples: int | None = None,
    background: bool = True,
    val_every: int = 10,
    iq: bool = True,
) -> abstract.Dataset:
    """Frames of a split, each a sample of ``{"radar": ..., "labels": ...}``.

    Args:
        split: ``train``, ``val`` or ``test`` (`load_splits`).
        grid: the BEV grid.
        n_chirps: chirp loops per frame.
        root: dataset directory holding the traces.
        labels: directory written by `prepare_labels`; traces without a
            label file are left out.
        stride: keep every `stride`-th labelled frame of each trace.
        samples: keep this many frames, spread evenly over the split.
        background: see `Labels`.
        val_every: see `load_splits`.
        iq: read the radar; without it, the traces hold their labels only
            (enough for `boundaries`), and the radar's metadata, about 10
            bytes per chirp loop of a trace, is not loaded.
    """
    traces = []
    for name in load_splits(val_every)[split]:
        path = os.path.join(labels, f"{name}.npz")
        if not os.path.exists(path):
            continue
        frames = Labels(path, grid, n_chirps, background, trace=len(traces))
        keep = np.arange(0, len(frames), stride)
        streams, sync = {"labels": frames}, {"labels": keep}
        if iq:
            streams["radar"] = radar(os.path.join(root, name, "radar"), n_chirps)
            sync["radar"] = frames.labels["radar_start"][keep]
        traces.append(tartanstar.Trace(streams, sync, name=name))
    frames = abstract.Dataset(traces)
    if samples is None:
        return frames
    return SampledDataset(
        frames, samples, mode=lambda n: np.arange(0, n, max(n // samples, 1))[:samples]
    )


def boundaries(traces: Iterable[abstract.Trace]) -> np.ndarray:
    """Free-space boundary ``(n, W)`` of the frames of `traces` (of a `dataset`),
    without reading the radar."""
    return np.concatenate([t["labels"].labels["boundary"][t.indices["labels"]] for t in traces])


class ToFrame(spec.Transform[dict, Frame[np.ndarray]]):
    """Sample transform: a sample of `dataset` as a `raven.tasks.Frame` with a
    batch axis of one, its detection target encoded on the grid.

    Args:
        grid: the BEV grid.
        max_objects: size of the padded ``objects`` array.
    """

    def __init__(self, grid: PolarGrid, max_objects: int = 32) -> None:
        self.grid, self.max_objects = grid, max_objects

    def __call__(self, data: dict) -> Frame[np.ndarray]:
        labels = data["labels"]
        objects = labels["objects"][: self.max_objects]
        padded = np.zeros((1, self.max_objects, 2), dtype=np.float32)
        padded[0, : len(objects)] = objects
        return Frame(
            iq=as_frames(data["radar"].iq)[0][None],
            background=labels["background"][None],
            det=encode_detections(objects, self.grid)[None],
            boundary=labels["boundary"][None],
            objects=padded,
            n_objects=np.array([len(objects)]),
            trace=labels["trace"][None],
            frame=labels["frame"][None],
        )
