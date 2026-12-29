"""Train RAVEN on Tartan*.

    uv run train.py --config configs/tartanstar.yaml --name baseline

Writes to ``<output>/<name>/``: ``config.yaml`` (the resolved experiment),
``log.jsonl``, ``last.pt`` (picked up by ``--resume``) and ``best.pt`` (the
checkpoint with the highest validation score).
"""

import argparse
import json
import math
import os
import time

import torch
import yaml

from raven.engine import (
    Experiment,
    constant_mask,
    evaluate,
    loader,
    pick_device,
    prepare,
    score_mask,
    subsample,
)
from raven.model import Raven
from raven.tasks import raven_loss


def learning_rate(step: int, cfg: dict) -> float:
    """Linear warm-up to ``lr``, then cosine decay to ``lr_final`` at the last step."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    progress = (step - cfg["warmup"]) / max(cfg["iterations"] - cfg["warmup"], 1)
    return cfg["lr_final"] + 0.5 * (cfg["lr"] - cfg["lr_final"]) * (
        1 + math.cos(math.pi * progress)
    )


def selection_score(metrics: dict, n_chirps: int) -> float:
    """Validation score used to pick ``best.pt``: full-frame mIoU + F1."""
    full = metrics["prefix"][n_chirps]
    return full["seg"]["miou"] + full["det"]["F1"]


def save(path: str, **state) -> None:
    """Write a checkpoint atomically."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="experiment file")
    parser.add_argument("--name", required=True, help="run directory under the config's `output`")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt if present")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides"
    )
    args = parser.parse_args()

    experiment = Experiment.load(args.config, args.set)
    run_dir = os.path.join(experiment.raw["output"], args.name)
    last_path, config_path = os.path.join(run_dir, "last.pt"), os.path.join(run_dir, "config.yaml")
    resume = args.resume and os.path.exists(last_path)
    if resume:
        experiment = Experiment.load(config_path)  # the run's own settings take precedence
    elif os.path.exists(last_path):
        raise SystemExit(f"{run_dir} already holds a run: pass --resume or pick another --name")
    else:
        os.makedirs(run_dir, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.safe_dump(experiment.raw, f, sort_keys=False)
    cfg, data_cfg, n_chirps = (
        experiment.raw["train"],
        experiment.raw["data"],
        experiment.model.n_chirps,
    )

    device = pick_device()
    torch.manual_seed(cfg["seed"])
    model = Raven(experiment.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    step, best = 0, -math.inf
    if resume:
        checkpoint = torch.load(last_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, best = checkpoint["step"], checkpoint["best"]

    def log(record: dict) -> None:
        print(json.dumps(record), flush=True)
        with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps(record) + "\n")

    train_set = experiment.dataset(experiment.splits["train"], data_cfg["train_stride"])
    val_set = experiment.dataset(experiment.splits["val"], data_cfg["eval_stride"])
    train_loader = loader(train_set, cfg["batch_size"], cfg["workers"], shuffle=True)
    val_loader = loader(
        subsample(val_set, cfg["val_frames"]), experiment.raw["eval"]["batch_size"], cfg["workers"]
    )
    print(
        f"{len(train_set)} training frames in {len(train_set.traces)} traces, "
        f"{len(val_loader.dataset)} of {len(val_set)} validation frames; "
        f"{sum(p.numel() for p in model.parameters()):,} parameters; starting at step {step}",
        flush=True,
    )

    if not resume and cfg["calibration_frames"] > 0:
        # Data-dependent initialisation on frames spread over the training set.
        frames = loader(
            subsample(train_set, cfg["calibration_frames"]), cfg["batch_size"], cfg["workers"]
        )
        x = torch.cat([prepare(batch, experiment.grid, device)["x"] for batch in frames])
        log({"step": 0, "calibration": model.calibrate(x, cfg["batch_size"])})
        del x
    elif not resume and experiment.model.input_norm == "global":
        raise ValueError('input_norm "global" measures its scale during calibration')
    if not resume:
        # The validation mIoU of one constant mask: what a model scores without its input.
        mask = constant_mask(experiment.dataset(experiment.splits["train"], 10), experiment.grid)
        log({"step": 0, "constant_mask_miou": score_mask(mask, val_set, experiment.grid)["miou"]})

    def batches():
        while True:
            yield from train_loader

    def checkpoint_state() -> dict:
        return dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            step=step,
            best=best,
            config=experiment.raw,
        )

    model.train()
    stream = batches()
    sums: dict[str, float] = {}
    window_start = last_save = time.time()
    data_seconds = 0.0
    while step < cfg["iterations"]:
        tick = time.time()
        batch = prepare(next(stream), experiment.grid, device)
        data_seconds += time.time() - tick
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)
        loss, terms = raven_loss(model(batch["x"]), batch["det"], batch["seg"], cfg["loss_weights"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {terms}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        terms["grad_norm"] = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
            )
        )
        optimizer.step()
        step += 1
        for key, value in terms.items():
            sums[key] = sums.get(key, 0.0) + value

        if step % cfg["log_interval"] == 0:
            elapsed = time.time() - window_start
            record = {
                "step": step,
                "lr": learning_rate(step - 1, cfg),
                "steps_per_s": cfg["log_interval"] / elapsed,
                "data_share": data_seconds / elapsed,
                **{key: value / cfg["log_interval"] for key, value in sums.items()},
            }
            if device.type == "cuda":
                record["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log(record)
            sums, data_seconds, window_start = {}, 0.0, time.time()

        validated = step % cfg["val_interval"] == 0 or step == cfg["iterations"]
        if validated:
            metrics = evaluate(model, val_loader, experiment, device, cfg["val_prefixes"])
            model.train()
            score = selection_score(metrics, n_chirps)
            log({"step": step, "val": metrics["prefix"], "score": score})
            if score > best:
                best = score
                save(os.path.join(run_dir, "best.pt"), **checkpoint_state())
            window_start = time.time()
        if validated or time.time() - last_save > 60 * cfg["checkpoint_minutes"]:
            save(last_path, **checkpoint_state())
            last_save = time.time()


if __name__ == "__main__":
    main()
