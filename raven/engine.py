"""Plumbing shared by the command-line scripts: experiment configuration, data
loaders, batch preparation and the evaluation loop."""

import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import yaml
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset

from .data import LabelConfig, TartanFrames, load_splits
from .model import Raven, RavenConfig
from .tasks import DetectionMeter, PolarGrid, SegmentationMeter, decode_detections, freespace_mask


@dataclass(frozen=True)
class Experiment:
    """A parsed experiment file (see ``configs/tartanstar.yaml``).

    Attributes:
        raw: the file's contents, with overrides applied and paths resolved;
            dumping it gives a self-contained experiment file.
        grid: the BEV grid.
        model: the architecture; its map sizes are taken from the grid.
        labels: the label parameters; the frame length is taken from the model.
        splits: trace names of the ``train``, ``val`` and ``test`` splits.
    """

    raw: dict
    grid: PolarGrid
    model: RavenConfig
    labels: LabelConfig
    splits: dict[str, list[str]]

    @classmethod
    def load(cls, path: str, overrides: Sequence[str] = ()) -> "Experiment":
        """Read an experiment file.

        Args:
            path: the YAML file.
            overrides: ``section.key=value`` assignments applied on top of
                the file, with values parsed as YAML.
        """
        with open(path) as f:
            raw = yaml.safe_load(f)
        for assignment in overrides:
            key, value = assignment.split("=", 1)
            *sections, leaf = key.split(".")
            node = raw
            for section in sections:
                node = node[section]
            if leaf not in node:
                raise KeyError(f"unknown configuration key {key!r}")
            node[leaf] = yaml.safe_load(value)
            if isinstance(node[leaf], str):
                try:  # YAML reads "1e-4" as a string
                    node[leaf] = float(value)
                except ValueError:
                    pass
        data = raw["data"]
        data["splits"] = os.path.abspath(os.path.join(os.path.dirname(path), data["splits"]))
        grid = PolarGrid.from_dict(raw["grid"])
        model = RavenConfig.from_dict(
            {**raw["model"], "det_shape": grid.det_shape, "seg_shape": grid.seg_shape}
        )
        labels = LabelConfig.from_dict({**raw["labels"], "n_chirps": model.n_chirps})
        return cls(raw, grid, model, labels, load_splits(data["splits"], data["val_every"]))

    def dataset(self, traces: Sequence[str], stride: int = 1) -> TartanFrames:
        """Frames of `traces`, keeping every `stride`-th labelled frame."""
        data = self.raw["data"]
        return TartanFrames(
            data["root"],
            data["labels"],
            traces,
            self.grid,
            self.model.n_chirps,
            stride,
            subtract_background=data["background"],
        )


def pick_device() -> torch.device:
    """The GPU granted to this process, or the CPU.

    A GPU is used only when ``CUDA_VISIBLE_DEVICES`` names one, as it does
    inside a Slurm allocation. A run started by hand on a shared node, where
    every GPU is visible, therefore stays on the CPU instead of landing on a
    GPU that belongs to someone else's job.
    """
    granted = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return torch.device("cuda" if granted and torch.cuda.is_available() else "cpu")


def loader(dataset: Dataset, batch_size: int, workers: int, shuffle: bool = False) -> DataLoader:
    """Data loader over `dataset`; shuffled loaders drop the last partial batch."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=workers,
        pin_memory=pick_device().type == "cuda",
        persistent_workers=shuffle and workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def subsample(dataset: Dataset, n_frames: int) -> Subset:
    """`n_frames` frames spread evenly over `dataset` (all of it if smaller)."""
    step = max(len(dataset) // n_frames, 1)
    return Subset(dataset, range(0, len(dataset), step)[:n_frames])


def prepare(batch: dict[str, Tensor], grid: PolarGrid, device: torch.device) -> dict[str, Tensor]:
    """Move a batch to `device`; replaces the raw samples by the float model input
    (background removed) and adds the segmentation target."""
    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    batch["x"] = batch["x"].float() - batch.pop("background").unsqueeze(1)
    batch["seg"] = freespace_mask(batch["boundary"], grid)
    return batch


def constant_mask(frames: TartanFrames, grid: PolarGrid, chunk: int = 256) -> Tensor:
    """The free-space prediction that ignores the radar.

    It is the same for every frame: the cells that are free in most of
    `frames` (training data). A model has to beat it to show that it reads
    its input at all, which absolute scores do not tell.

    Returns:
        Logits ``(1, H'', W'')``, positive where the cell is predicted free.
    """
    free = torch.zeros(1, *grid.seg_shape, dtype=torch.float64)
    for boundary in torch.from_numpy(frames.boundaries()).split(chunk):
        free += freespace_mask(boundary, grid).sum(dim=0)
    return torch.where(free > len(frames) / 2, 1.0, -1.0)


def score_mask(mask: Tensor, frames: TartanFrames, grid: PolarGrid, chunk: int = 256) -> dict:
    """Free-space scores (see `SegmentationMeter`) of one mask predicted for all `frames`."""
    meter = SegmentationMeter()
    for boundary in torch.from_numpy(frames.boundaries()).split(chunk):
        target = freespace_mask(boundary, grid)
        meter.update(mask.expand_as(target), target)
    return meter.compute()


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


@torch.no_grad()
def novelty_curve(
    model: Raven, data: DataLoader, grid: PolarGrid, device: torch.device
) -> list[float]:
    """Mean block novelty along the frame over the frames in `data` (encoder only)."""
    model.eval()
    total, frames = torch.zeros(model.cfg.n_chirps // model.cfg.exit_block), 0
    for batch in data:
        z = model.encode(prepare(batch, grid, device)["x"])
        total += model.block_novelty(z).sum(dim=0).cpu()
        frames += len(z)
    return (total / max(frames, 1)).tolist()


@torch.no_grad()
def evaluate(
    model: Raven,
    data: DataLoader,
    experiment: Experiment,
    device: torch.device,
    prefixes: Sequence[int] | None = None,
    exit_thresholds: Sequence[float] = (),
) -> dict:
    """Segmentation and detection scores of `model` on `data`.

    Args:
        model: the model to evaluate (switched to eval mode).
        data: batches from a `TartanFrames` dataset.
        experiment: supplies the grid and the ``eval`` settings.
        device: where to run.
        prefixes: chirp-prefix lengths to score; defaults to the model's
            training prefixes.
        exit_thresholds: novelty thresholds ``tau`` at which to score every
            frame at its own early-exit length; the possible exit lengths
            must then be among `prefixes`.

    Returns:
        ``{"frames": n, "prefix": {L: {"seg": ..., "det": ...}}}`` and, with
        thresholds, ``"early_exit": {tau: ...}`` holding the scores at the
        exit, the histogram of exit lengths and their mean, and ``"novelty"``,
        the mean block novelty along the frame.
    """
    cfg, grid = experiment.raw["eval"], experiment.grid
    prefixes = tuple(model.cfg.prefixes if prefixes is None else prefixes)

    def meters() -> dict:
        return {"seg": SegmentationMeter(), "det": DetectionMeter(cfg["match_distance"])}

    per_prefix = {length: meters() for length in prefixes}
    exits = {tau: (meters(), Counter()) for tau in exit_thresholds}
    novelty, frames = torch.zeros(model.cfg.n_chirps // model.cfg.exit_block), 0
    model.eval()
    for batch in data:
        batch = prepare(batch, grid, device)
        z = model.encode(batch["x"])
        outputs = model.decode(z, prefixes)
        objects = [
            o[:n].cpu().numpy() for o, n in zip(batch["objects"], batch["n_objects"], strict=True)
        ]
        frames += len(objects)
        detections = {}
        for length, maps in outputs.items():
            per_prefix[length]["seg"].update(maps["seg"], batch["seg"])
            detections[length] = decode_detections(
                maps["det"], grid, cfg["min_score"], cfg["nms_distance"]
            )
            for found, truth in zip(detections[length], objects, strict=True):
                per_prefix[length]["det"].update(found, truth)
        if exits:
            novelty += model.block_novelty(z).sum(dim=0).cpu()
        for tau, (group, lengths) in exits.items():
            for i, length in enumerate(model.exit_length(z, tau).tolist()):
                lengths[length] += 1
                group["seg"].update(outputs[length]["seg"][i : i + 1], batch["seg"][i : i + 1])
                group["det"].update(detections[length][i], objects[i])

    def scores(group: dict) -> dict:
        return {name: meter.compute() for name, meter in group.items()}

    result = {
        "frames": frames,
        "prefix": {length: scores(group) for length, group in per_prefix.items()},
    }
    if exits:
        result["novelty"] = (novelty / max(frames, 1)).tolist()
        result["early_exit"] = {
            tau: {
                **scores(group),
                "lengths": dict(sorted(lengths.items())),
                "mean_length": sum(k * v for k, v in lengths.items()) / max(frames, 1),
            }
            for tau, (group, lengths) in exits.items()
        }
    return result
