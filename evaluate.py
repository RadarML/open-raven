"""Evaluate a trained RAVEN model.

    uv run evaluate.py /data0/projects/open-raven/results/raven/baseline
    uv run evaluate.py /data0/projects/open-raven/runs/baseline --split val

Scores the best checkpoint of a run (of `train.py`, or of the script that
preceded it; see `raven.run.load`) on a split: at every chirp-prefix length,
under the early-exit rule, and per scene category, next to the score of a
constant free-space mask that ignores the radar; and reports the model's
size, multiply-accumulates and latency. The results are printed and written to
``<run>/eval/<split>.json``; ``--figures N`` also saves N example frames to
``<run>/eval/figures``.
"""

import json
import os
import time
from collections import Counter, defaultdict
from typing import Literal

import hydra
import numpy as np
import torch
import tyro

from raven.data import boundaries, trace_categories
from raven.model import Raven, knee_threshold
from raven.run import RavenModule, accelerator, load
from raven.tasks import constant_mask, decode_detections, freespace_mask, score_mask


@torch.no_grad()
def novelty(model: Raven, batches, device: torch.device) -> list[float]:
    """Mean block novelty along the frame over `batches` (encoder only)."""
    total, frames = 0.0, 0
    for batch in batches:
        z = model.encode(model.inputs(batch.to(device)))
        total, frames = total + model.block_novelty(z).sum(dim=0).cpu(), frames + len(z)
    return (total / frames).tolist()


@torch.no_grad()
def scores(module: RavenModule, batches, device: torch.device, thresholds, category) -> dict:
    """Scores (`raven.tasks.TaskMeters`) at every training prefix length, at
    the early exit for each of `thresholds`, and per scene category (the
    category of each trace index in `category`) at the full frame length."""
    model = module.model
    prefixes, n_chirps = model.cfg.prefixes, model.cfg.n_chirps
    per_prefix = {length: module.meters() for length in prefixes}
    per_exit = {tau: (module.meters(), Counter()) for tau in thresholds}
    per_category, novelty, frames = defaultdict(module.meters), 0.0, 0
    for batch in batches:
        batch = batch.to(device)
        z = model.encode(model.inputs(batch))
        maps = model.decode(z, prefixes)
        frames += len(z)
        novelty = novelty + model.block_novelty(z).sum(dim=0).cpu()
        for length, meters in per_prefix.items():
            meters.update(*maps.at(length), batch)
        for name in {category[t] for t in batch.trace.tolist()}:
            members = torch.tensor([category[t] == name for t in batch.trace.tolist()])
            per_category[name].update(*(m[members] for m in maps.at(n_chirps)), batch[members])
        for tau, (meters, lengths) in per_exit.items():
            exits = model.exit_length(z, tau)
            for length in exits.unique().tolist():
                members = exits == length
                meters.update(*(m[members] for m in maps.at(length)), batch[members])
                lengths[length] += int(members.sum())
    return {
        "frames": frames,
        "prefix": {length: meters.compute() for length, meters in per_prefix.items()},
        "novelty": (novelty / frames).tolist(),
        "early_exit": {
            tau: {
                **meters.compute(),
                "lengths": dict(sorted(lengths.items())),
                "mean_length": sum(k * v for k, v in lengths.items()) / frames,
            }
            for tau, (meters, lengths) in per_exit.items()
        },
        "category": {
            name: {"frames": meters.frames, **meters.compute()}
            for name, meters in sorted(per_category.items())
        },
    }


@torch.no_grad()
def latency(model: Raven, n_chirps: int, device: torch.device, repeats: int) -> float:
    """Median wall-clock milliseconds to process one frame of `n_chirps` chirps."""
    cfg = model.cfg
    x = torch.randn(1, n_chirps, cfg.n_rx, cfg.n_samples, 2, device=device)
    times = []
    for _ in range(repeats + 5):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.decode(model.encode(x), [n_chirps])
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times[5:]))  # the first runs warm up


@torch.no_grad()
def save_figures(module: RavenModule, batches, names, device, out_dir: str) -> None:
    """Save predictions next to targets for the frames in `batches`; `names`
    are the trace names of the dataset."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid, scoring = module.objective.grid, module.scoring
    os.makedirs(out_dir, exist_ok=True)
    extent = (-grid.azimuth_fov / 2, grid.azimuth_fov / 2, 0, grid.range_max)
    for batch in batches:
        batch = batch.to(device)
        det, seg = module.model(batch, prefixes=[module.model.cfg.n_chirps]).at(
            module.model.cfg.n_chirps
        )
        found = decode_detections(det, grid, scoring["min_score"], scoring["nms_distance"])
        target = freespace_mask(batch.boundary, grid)
        for i, detections in enumerate(found):
            detections, truth = detections[detections[:, 2] >= 0.5], batch.labelled(i)
            panels = {
                "free space (target)": target[i],
                "free space (predicted)": torch.sigmoid(seg[i]),
                "objectness (predicted)": torch.sigmoid(det[i, 0]),
            }
            figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
            for axis, (title, image) in zip(axes, panels.items(), strict=True):
                axis.imshow(
                    image.cpu().numpy(),
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                    vmin=0,
                    vmax=1,
                )
                axis.set(title=title, xlabel="azimuth (deg)")
            axes[0].set_ylabel("range (m)")
            axes[2].plot(truth[:, 1], truth[:, 0], "wo", mfc="none", ms=12, label="object (target)")
            axes[2].plot(
                detections[:, 1], detections[:, 0], "rx", ms=8, label="detection (score >= 0.5)"
            )
            axes[2].legend(loc="upper right", fontsize=8)
            figure.tight_layout()
            name = f"{names[int(batch.trace[i])]}_{int(batch.frame[i]):05d}.png"
            figure.savefig(os.path.join(out_dir, name), dpi=80)
            plt.close(figure)


def main(
    path: str,
    /,
    split: Literal["train", "val", "test"] = "test",
    figures: int = 0,
    latency_repeats: int = 30,
    overrides: tuple[str, ...] = (),
) -> None:
    """Evaluate the best checkpoint of a run.

    Args:
        path: run directory.
        split: split to score.
        figures: number of example frames to save.
        latency_repeats: timed forward passes per prefix length (median reported).
        overrides: settings applied on top of the run's configuration, e.g.
            ``data.num_workers=4``.
    """
    cfg, module, datamodule, weights = load(path, overrides)
    device = torch.device(accelerator())
    module.to(device)
    model, grid = module.model, module.objective.grid
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)

    def frames(split: str, **kwargs):
        factory = hydra.utils.instantiate(cfg.datamodule.dataset[split], _convert_="all")
        return factory(**{"stride": cfg.data.eval_stride, "samples": None, **kwargs})

    def batches(dataset):
        return datamodule.dataloader(dataset, mode="test")

    # Early-exit thresholds: the paper's, and the knee of the novelty curve on validation data.
    curve = novelty(model, batches(frames("val", samples=cfg.meta.val_frames)), device)
    thresholds = {model.cfg.exit_threshold: "paper", knee_threshold(curve): "validation knee"}

    data, category = frames(split), trace_categories()
    results = {
        "weights": weights,
        "step": checkpoint.get("global_step", checkpoint.get("step")),
        "split": split,
    }
    results |= scores(
        module, batches(data), device, thresholds, [category[t.name] for t in data.traces]
    )
    results["exit_thresholds"] = thresholds
    results["novelty_validation"] = curve

    # The reference a model must beat: one free-space mask for every frame.
    mask = constant_mask(boundaries(frames("train", iq=False).traces), grid)
    results["prior_miou"] = score_mask(mask, boundaries(data.traces), grid)["miou"]
    for name, group in results["category"].items():
        members = [t for t in data.traces if category[t.name] == name]
        group["prior_miou"] = score_mask(mask, boundaries(members), grid)["miou"]

    # Cost of each prefix length, and its expectation under the early exit.
    cost = {}
    for length in model.cfg.prefixes:
        complexity = model.complexity(length)
        total, decoders = complexity["total"]["macs"], complexity["decoders"]
        cost[length] = {
            "gmacs": total / 1e9,
            "gmacs_paper_order": (total - decoders["macs"] + decoders["macs_project_then_pool"])
            / 1e9,
            "latency_ms": latency(model, length, device, latency_repeats),
        }
    for group in results["early_exit"].values():
        share = {length: count / results["frames"] for length, count in group["lengths"].items()}
        group["cost"] = {
            key: sum(share[length] * cost[length][key] for length in share)
            for key in ("gmacs", "gmacs_paper_order", "latency_ms")
        }
    results["cost"] = {
        "parameters": model.complexity()["total"]["params"],
        "stages": model.complexity(),
        "prefix": cost,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }

    os.makedirs(os.path.join(path, "eval"), exist_ok=True)
    with open(os.path.join(path, "eval", f"{split}.json"), "w") as f:
        json.dump(results, f, indent=1)

    def row(name: str, scores: dict, cost: dict | None = None) -> str:
        seg, det = scores["seg"], scores["det"]
        text = (
            f"{name:>14} {seg['miou']:6.3f} {det['mAP']:6.3f} {det['mAR']:6.3f} {det['F1']:6.3f} "
            f"{det['ap']:6.3f} {det['range_error_m']:6.2f} {det['azimuth_error_deg']:6.2f}"
        )
        if cost:
            text += f" {cost['gmacs']:7.3f} {cost['latency_ms']:8.1f}"
        return text

    print(f"{split}: {results['frames']} frames, checkpoint at step {results['step']}")
    columns = ("mIoU", "mAP", "mAR", "F1", "AP", "RE(m)", "AE(d)")
    print(" " * 14 + "".join(f" {c:>6}" for c in columns) + f" {'GMACs':>7} {'ms':>8}")
    for length, group in results["prefix"].items():
        print(row(f"{length} chirps", group, cost[length]))
    for tau, group in results["early_exit"].items():
        print(row(f"exit {tau:.3g}", group, group["cost"]) + f"   tau from the {thresholds[tau]}")
        print(f"{'':>14} exit lengths {group['lengths']}, mean {group['mean_length']:.0f} chirps")
    print("block novelty: " + " ".join(f"{v:.4f}" for v in results["novelty"]))
    print(f"{'constant mask':>14} {results['prior_miou']:6.3f}   (same prediction for every frame)")
    for name, group in results["category"].items():
        print(
            row(name, group)
            + f"   ({group['frames']} frames; constant mask {group['prior_miou']:.3f})"
        )

    if figures:
        sample = frames(split, samples=figures)
        names = [t.name for t in data.traces]
        save_figures(module, batches(sample), names, device, os.path.join(path, "eval", "figures"))


if __name__ == "__main__":
    tyro.cli(main)
