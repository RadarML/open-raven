"""Train RAVEN on Tartan*.

    uv run train.py meta.version=baseline
    uv run train.py meta.version=beams model.front_end=beams meta.steps=50000

Runs are configured with Hydra (`configs/default.yaml`) and trained with the
NRDK's Lightning module (`raven.run.RavenModule`). A run is written to
`{meta.results}/{meta.name}/{meta.version}` in the layout of
`nrdk.framework.Result`: the configuration in `.hydra/`, TensorBoard logs,
`checkpoints/` (the best by `score/val`, and `last.ckpt`) and
`checkpoints.yaml`. A new run starts with the data-dependent initialisation
(`Raven.calibrate`) and logs, as `constant_mask/val`, the validation mIoU of a
free-space mask that ignores the radar; `meta.resume=true` continues from
`last.ckpt` instead (see `slurm/train.sbatch`).
"""

import logging
import os

import hydra
import lightning
import torch
import yaml
from nrdk.config import configure_rich_logging
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset

from raven.data import boundaries
from raven.model import Raven
from raven.run import RavenModule, accelerator
from raven.tasks import constant_mask, score_mask


def start(cfg: DictConfig, module: RavenModule, datamodule, device: torch.device) -> dict:
    """Calibrate a new model, and score the constant free-space mask."""
    n, metrics = cfg.meta.calibration_frames, {}
    if n > 0:  # on frames spread evenly over the training set
        train = datamodule.dataset("train")
        frames = Subset(train, range(0, len(train), max(len(train) // n, 1))[:n])
        batches = DataLoader(
            frames, cfg.datamodule.batch_size, num_workers=cfg.datamodule.num_workers,
            collate_fn=datamodule.transforms.collate,
        )  # fmt: skip
        x = torch.cat([Raven.inputs(batch.to(device)) for batch in batches])
        calibration = module.model.to(device).calibrate(x, cfg.datamodule.batch_size)
        metrics |= {f"calibration/{k}": v for k, v in calibration.items()}
    elif cfg.model.input_norm == "global":
        raise ValueError('input_norm "global" measures its scale during calibration')

    def frames(split: str, stride: int):
        factory = hydra.utils.instantiate(cfg.datamodule.dataset[split], _convert_="all")
        return factory(stride=stride, samples=None, iq=False)

    grid = module.objective.grid
    mask = constant_mask(boundaries(frames("train", 10).traces), grid)
    val = boundaries(frames("val", cfg.data.eval_stride).traces)
    return metrics | {"constant_mask/val": score_mask(mask, val, grid)["miou"]}


@hydra.main(version_base=None, config_path="configs", config_name="default")
def train(cfg: DictConfig) -> None:
    """Train the configured model."""
    configure_rich_logging(logging.INFO)
    lightning.seed_everything(cfg.meta.seed, workers=True)

    def make(name: str, **kwargs):
        return hydra.utils.instantiate(cfg[name], _convert_="all", **kwargs)

    transforms = make("transforms")
    datamodule = make("datamodule", transforms=transforms)
    module = make("lightningmodule", transforms=transforms)
    trainer = make("trainer", accelerator=accelerator())
    last = os.path.join(trainer.log_dir, "checkpoints", "last.ckpt")
    resume = cfg.meta.resume and os.path.exists(last)
    if not resume:
        metrics = start(cfg, module, datamodule, torch.device(accelerator()))
        logging.info(metrics)
        trainer.logger.log_metrics(metrics, step=0)
    trainer.fit(module, datamodule=datamodule, ckpt_path=last if resume else None)

    saved = trainer.checkpoint_callback
    if saved is not None and saved.best_model_path:
        index = {
            "best": os.path.basename(saved.best_model_path),
            "best_k": {os.path.basename(k): float(v) for k, v in saved.best_k_models.items()},
        }
        with open(os.path.join(trainer.log_dir, "checkpoints.yaml"), "w") as f:
            yaml.safe_dump(index, f, sort_keys=False)


if __name__ == "__main__":
    train()
