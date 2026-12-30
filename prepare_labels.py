"""Generate RAVEN's training targets for Tartan*.

    uv run prepare_labels.py --workers 32

Writes one ``<trace>.npz`` per trace of the train and test splits to the
configured ``data.labels`` directory (targets, and the recording's static
radar background), together with ``summary.json`` (frames labelled and
skipped per trace). Traces that already have a label file are skipped, so an
interrupted run can simply be started again. Settings come from
``configs/default.yaml`` (``data``, ``grid`` and ``labels``).
"""

import json

import hydra
import tyro

from raven.data import load_splits, prepare_labels
from raven.run import config


def main(
    workers: int = 8,
    traces: list[str] | None = None,
    overwrite: bool = False,
    overrides: tuple[str, ...] = (),
) -> None:
    """Label the traces of every split.

    Args:
        workers: processes (one trace each).
        traces: label only these traces.
        overwrite: redo existing label files.
        overrides: Hydra overrides of the configuration, e.g. ``labels.max_tilt=30``.
    """
    cfg = config(overrides)
    data = cfg.data
    traces = traces or sorted(set().union(*load_splits(data.val_every).values()))
    grid, labels = (hydra.utils.instantiate(cfg[k], _convert_="all") for k in ("grid", "labels"))
    summary = prepare_labels(data.root, data.labels, traces, grid, labels, workers, overwrite)
    labelled = sum(tally.get("labelled", 0) for tally in summary.values())
    print(f"{labelled} frames labelled in {sum('labelled' in t for t in summary.values())} traces")
    for outcome in ("skipped", "failed"):
        affected = {name: tally[outcome] for name, tally in summary.items() if outcome in tally}
        print(f"{len(affected)} traces {outcome}: {json.dumps(affected, indent=1)}")


if __name__ == "__main__":
    tyro.cli(main)
