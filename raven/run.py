"""Training and evaluation plumbing around the NRDK.

* `optimizer` -- Adam with the warm-up and cosine schedule, for the
  ``optimizer`` of the Lightning module.
* `RavenModule` -- `nrdk.framework.NRDKLightningModule` with whole-split
  validation scores, by which the best checkpoint is chosen.
* `accelerator`, `config`, `load` -- where to run, and the configuration,
  model and data of a run.
"""

import math
import os
from collections.abc import Callable, Iterable, Sequence

import hydra
import torch
import yaml
from abstract_dataloader.ext.lightning import ADLDataModule
from nrdk.framework import NRDKLightningModule, Result
from omegaconf import DictConfig, OmegaConf
from torch import nn

from .model import Raven
from .tasks import Frame, RavenObjective, TaskMeters

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs")


def optimizer(
    parameters: Iterable[nn.Parameter],
    lr: float,
    weight_decay: float,
    steps: int,
    warmup: int,
    lr_final: float,
) -> torch.optim.Adam:
    """Adam (paper: rate 1e-4, weight decay 5e-6) whose rate rises linearly
    over the first `warmup` steps and then falls along a cosine to `lr_final`
    at `steps` (ours).

    For the `optimizer` of an `NRDKLightningModule`, with all arguments but
    the parameters bound. The rate is set before each step from a step count
    kept in the parameter group, so that it is saved with the optimizer.
    """
    adam = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)

    def schedule(optimizer: torch.optim.Optimizer, *_: object) -> None:
        for group in optimizer.param_groups:
            step = group["step"] = group.get("step", -1) + 1
            if step < warmup:
                group["lr"] = lr * (step + 1) / warmup
            else:
                progress = (step - warmup) / max(steps - warmup, 1)
                group["lr"] = lr_final + 0.5 * (lr - lr_final) * (1 + math.cos(math.pi * progress))

    adam.register_step_pre_hook(schedule)
    return adam


class RavenModule(NRDKLightningModule[Raven, Frame, Frame, object]):
    """The NRDK's Lightning module, validated on whole splits.

    Training is the NRDK's. Validation decodes the prefixes `val_prefixes`
    only and, besides the loss terms of each batch, logs the scores of the
    whole split at each of them: ``miou/L/val``, ``F1/L/val``, ``mAP/L/val``
    and ``mAR/L/val`` (`raven.tasks.TaskMeters`), and ``score/val``, the
    mIoU + F1 of the longest prefix (the full frame), by which the best
    checkpoint is chosen. ``grad_norm/train`` is the gradient norm before
    clipping.

    Args:
        model, objective, optimizer, transforms, vis_interval, vis_samples:
            see `NRDKLightningModule`.
        val_prefixes: prefix lengths that are validated.
        min_score, nms_distance, match_distance: detection decoding and
            matching (`raven.tasks.TaskMeters`).
    """

    def __init__(
        self,
        model: Raven,
        objective: RavenObjective,
        optimizer: Callable[[Iterable[nn.Parameter]], torch.optim.Optimizer],
        transforms=None,
        vis_interval: int = 0,
        vis_samples: int = 16,
        val_prefixes: Sequence[int] = (32, 64, 256),
        min_score: float = 0.05,
        nms_distance: float = 0.5,
        match_distance: float = 1.0,
    ) -> None:
        super().__init__(model, objective, optimizer, transforms, vis_interval, vis_samples)
        self.val_prefixes = tuple(val_prefixes)
        self.scoring = dict(
            min_score=min_score, nms_distance=nms_distance, match_distance=match_distance
        )

    def meters(self) -> TaskMeters:
        """Fresh scores of a split (`raven.tasks.TaskMeters`)."""
        return TaskMeters(self.objective.grid, **self.scoring)

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        self.log("grad_norm/train", torch.nn.utils.get_total_norm(grads), on_step=True)

    def on_validation_epoch_start(self) -> None:
        self._meters = {length: self.meters() for length in self.val_prefixes}

    def validation_step(self, batch: Frame, batch_idx: int) -> None:
        y_true = self.transform(batch)
        y_pred = self.model(y_true, self.val_prefixes)
        loss, metrics = self.objective(y_true, y_pred, train=False)
        self.log_dict({f"{k}/val": v.mean() for k, v in metrics.items()})
        self.log("loss/val", loss.mean())
        for length, meters in self._meters.items():
            meters.update(*y_pred.at(length), y_true)
        if batch_idx == 0 and self.global_rank == 0 and self.vis_interval > 0:
            samples = self._get_val_samples()
            if samples is not None:
                self.log_visualizations(*self(samples, device=loss.device), split="val")

    def on_validation_epoch_end(self) -> None:
        for length, meters in self._meters.items():
            scores = meters.compute()
            seg, det = scores["seg"], scores["det"]
            self.log_dict(
                {
                    f"miou/{length}/val": seg["miou"],
                    **{f"{k}/{length}/val": det[k] for k in ("F1", "mAP", "mAR")},
                }
            )
        self.log("score/val", seg["miou"] + det["F1"])


def accelerator() -> str:
    """``cuda`` if this process was granted a GPU, else ``cpu``.

    A GPU counts as granted when ``CUDA_VISIBLE_DEVICES`` names one, as it
    does inside a Slurm allocation. A run started by hand on a shared node,
    where every GPU is visible, therefore stays off the GPUs of other jobs.
    """
    granted = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return "cuda" if granted and torch.cuda.is_available() else "cpu"


def config(overrides: Sequence[str] = ()) -> DictConfig:
    """``configs/default.yaml`` with Hydra `overrides`, as `train.py` sees it."""
    with hydra.initialize_config_dir(os.path.abspath(CONFIG), version_base=None):
        return hydra.compose("default", list(overrides))


def legacy(path: str, overrides: Sequence[str] = ()) -> DictConfig:
    """The configuration of a run of the training script that preceded the
    NRDK (``config.yaml`` and ``best.pt``): its data, grid, model and label
    settings carry over into ``configs/default.yaml``; then `overrides`."""
    with open(os.path.join(path, "config.yaml")) as f:
        old = yaml.safe_load(f)
    cfg = config(["meta.version=legacy"])
    cfg = OmegaConf.merge(
        cfg,
        {
            "grid": old["grid"],
            "model": old["model"],
            "labels": old["labels"],
            "data": {"background": old["data"]["background"]},
        },
    )
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))


def load(
    path: str, overrides: Sequence[str] = ()
) -> tuple[DictConfig, RavenModule, ADLDataModule, str]:
    """Configuration, model (best weights, in eval mode) and data of a run.

    Args:
        path: a run directory of `train.py`, or of the training script that
            preceded the NRDK (see `legacy`).
        overrides: dotlist settings applied on top of the run's
            configuration, e.g. ``data.num_workers=4``.

    Returns:
        The configuration, the module, the data module, and the weights file.
    """
    if os.path.exists(os.path.join(path, "best.pt")):
        cfg, weights = legacy(path, overrides), os.path.join(path, "best.pt")
    else:
        result = Result(path)
        cfg = OmegaConf.merge(result.config(), OmegaConf.from_dotlist(list(overrides)))
        weights = result.best

    def make(name: str, **kwargs):
        return hydra.utils.instantiate(cfg[name], _convert_="all", **kwargs)

    transforms = make("transforms")
    datamodule = make("datamodule", transforms=transforms)
    module = make("lightningmodule", transforms=transforms)
    missing, unexpected = module.load_weights(weights)
    if missing or unexpected:
        raise ValueError(f"{weights} does not match the model: {missing=}, {unexpected=}")
    return cfg, module.eval(), datamodule, weights
