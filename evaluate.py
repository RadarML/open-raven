"""Evaluate a trained RAVEN model.

    uv run evaluate.py --run /data0/projects/open-raven/runs/baseline

Scores a checkpoint on a split: at every chirp-prefix length, under the
early-exit rule, and per scene category, next to the score of a constant
free-space mask that ignores the radar; and reports the model's size,
multiply-accumulates and latency. The results are printed and written to
``<run>/eval_<split>.json``; ``--figures N`` also saves N example frames.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from raven.data import trace_categories
from raven.engine import (
    Experiment,
    constant_mask,
    evaluate,
    knee_threshold,
    loader,
    novelty_curve,
    pick_device,
    prepare,
    score_mask,
    subsample,
)
from raven.model import Raven
from raven.tasks import decode_detections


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
        model(x, prefixes=[n_chirps])
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * float(np.median(times[5:]))  # the first runs warm up


@torch.no_grad()
def save_figures(model, dataset, experiment, device, out_dir: str, count: int) -> None:
    """Save predictions next to targets for `count` evenly spaced frames."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid, cfg = experiment.grid, experiment.raw["eval"]
    os.makedirs(out_dir, exist_ok=True)
    extent = (-grid.azimuth_fov / 2, grid.azimuth_fov / 2, 0, grid.range_max)
    for batch in loader(subsample(dataset, count), 1, 0):
        batch = prepare(batch, grid, device)
        maps = model(batch["x"], prefixes=[model.cfg.n_chirps])[model.cfg.n_chirps]
        found = decode_detections(maps["det"], grid, cfg["min_score"], cfg["nms_distance"])[0]
        found = found[found[:, 2] >= 0.5]
        truth = batch["objects"][0, : batch["n_objects"][0]].cpu().numpy()
        panels = {
            "free space (target)": batch["seg"][0, 0],
            "free space (predicted)": torch.sigmoid(maps["seg"][0, 0]),
            "objectness (predicted)": torch.sigmoid(maps["det"][0, 0]),
        }
        figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
        for axis, (title, image) in zip(axes, panels.items(), strict=True):
            axis.imshow(
                image.cpu().numpy(), origin="lower", extent=extent, aspect="auto", vmin=0, vmax=1
            )
            axis.set(title=title, xlabel="azimuth (deg)")
        axes[0].set_ylabel("range (m)")
        axes[2].plot(truth[:, 1], truth[:, 0], "wo", mfc="none", ms=12, label="object (target)")
        axes[2].plot(found[:, 1], found[:, 0], "rx", ms=8, label="detection (score >= 0.5)")
        axes[2].legend(loc="upper right", fontsize=8)
        name = f"{dataset.traces[int(batch['trace'][0])]}_{int(batch['frame'][0]):05d}.png"
        figure.tight_layout()
        figure.savefig(os.path.join(out_dir, name), dpi=80)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="run directory written by train.py")
    parser.add_argument("--checkpoint", default="best.pt", help="checkpoint file in the run")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--figures", type=int, default=0, help="number of example frames to save")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides"
    )
    args = parser.parse_args()

    experiment = Experiment.load(os.path.join(args.run, "config.yaml"), args.set)
    cfg, data_cfg = experiment.raw["eval"], experiment.raw["data"]
    device = pick_device()
    checkpoint = torch.load(os.path.join(args.run, args.checkpoint), map_location=device)
    model = Raven(experiment.model).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    def frames(traces: list[str]):
        return experiment.dataset(traces, data_cfg["eval_stride"])

    def run(traces: list[str], **options) -> dict:
        batches = loader(frames(traces), cfg["batch_size"], cfg["workers"])
        return evaluate(model, batches, experiment, device, **options)

    # The reference a model must beat: one free-space mask for every frame.
    mask = constant_mask(frames(experiment.splits["train"]), experiment.grid)

    def prior(traces: list[str]) -> float:
        return score_mask(mask, frames(traces), experiment.grid)["miou"]

    # Early-exit thresholds: the paper's, and the knee of the novelty curve on validation data.
    validation = subsample(frames(experiment.splits["val"]), experiment.raw["train"]["val_frames"])
    curve = novelty_curve(
        model, loader(validation, cfg["batch_size"], cfg["workers"]), experiment.grid, device
    )
    thresholds = {model.cfg.exit_threshold: "paper", knee_threshold(curve): "validation knee"}

    traces = experiment.splits[args.split]
    results = {"checkpoint": args.checkpoint, "step": checkpoint["step"], "split": args.split}
    results.update(run(traces, exit_thresholds=list(thresholds)))
    results["exit_thresholds"] = thresholds
    results["novelty_validation"] = curve
    results["prior_miou"] = prior(traces)

    # Per scene category, at the full frame length.
    category = trace_categories(data_cfg["splits"])
    n_chirps = experiment.model.n_chirps
    results["category"] = {}
    for name in sorted({category[t] for t in traces}):
        members = [t for t in traces if category[t] == name]
        scores = run(members, prefixes=[n_chirps])
        if not scores["frames"]:
            continue
        results["category"][name] = {
            "frames": scores["frames"],
            **scores["prefix"][n_chirps],
            "prior_miou": prior(members),
        }

    # Cost of each prefix length, and its expectation under the early exit.
    cost = {}
    for length in model.cfg.prefixes:
        complexity = model.complexity(length)
        cost[length] = {
            "gmacs": complexity["total"]["macs"] / 1e9,
            "gmacs_paper_order": (
                complexity["total"]["macs"]
                - complexity["decoders"]["macs"]
                + complexity["decoders"]["macs_project_then_pool"]
            )
            / 1e9,
            "latency_ms": latency(model, length, device, cfg["latency_repeats"]),
        }
    for scores in results["early_exit"].values():
        share = {length: count / results["frames"] for length, count in scores["lengths"].items()}
        scores["cost"] = {
            key: sum(share[length] * cost[length][key] for length in share)
            for key in ("gmacs", "gmacs_paper_order", "latency_ms")
        }
    results["cost"] = {
        "parameters": model.complexity()["total"]["params"],
        "stages": model.complexity(),
        "prefix": cost,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
    }

    with open(os.path.join(args.run, f"eval_{args.split}.json"), "w") as f:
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

    print(f"{args.split}: {results['frames']} frames, checkpoint at step {checkpoint['step']}")
    columns = ("mIoU", "mAP", "mAR", "F1", "AP", "RE(m)", "AE(d)")
    print(" " * 14 + "".join(f" {c:>6}" for c in columns) + f" {'GMACs':>7} {'ms':>8}")
    for length, scores in results["prefix"].items():
        print(row(f"{length} chirps", scores, cost[length]))
    for tau, scores in results["early_exit"].items():
        print(row(f"exit {tau:.3g}", scores, scores["cost"]) + f"   tau from the {thresholds[tau]}")
        print(f"{'':>14} exit lengths {scores['lengths']}, mean {scores['mean_length']:.0f} chirps")
    print("block novelty: " + " ".join(f"{v:.4f}" for v in results["novelty"]))
    print(f"{'constant mask':>14} {results['prior_miou']:6.3f}   (same prediction for every frame)")
    for name, scores in results["category"].items():
        print(
            row(name, scores)
            + f"   ({scores['frames']} frames; constant mask {scores['prior_miou']:.3f})"
        )

    if args.figures:
        dataset = experiment.dataset(traces, data_cfg["eval_stride"])
        save_figures(
            model, dataset, experiment, device, os.path.join(args.run, "figures"), args.figures
        )


if __name__ == "__main__":
    main()
