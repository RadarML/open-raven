"""Generate RAVEN's training targets for Tartan*.

    uv run prepare_labels.py --config configs/tartanstar.yaml --workers 32

Writes one ``<trace>.npz`` per trace of the train and test splits to the
config's ``data.labels`` directory (targets, and the recording's static radar
background), together with ``summary.json`` (frames labelled and skipped per
trace). Traces that already have a label file are skipped, so an interrupted
run can simply be started again.
"""

import argparse
import json

from raven.data import prepare_labels
from raven.engine import Experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="experiment file")
    parser.add_argument("--workers", type=int, default=8, help="processes (one trace each)")
    parser.add_argument("--traces", nargs="*", help="label only these traces")
    parser.add_argument("--overwrite", action="store_true", help="redo existing label files")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides"
    )
    args = parser.parse_args()

    experiment = Experiment.load(args.config, args.set)
    data = experiment.raw["data"]
    traces = args.traces or sorted(set().union(*experiment.splits.values()))
    summary = prepare_labels(
        data["root"],
        data["labels"],
        traces,
        experiment.grid,
        experiment.labels,
        args.workers,
        args.overwrite,
    )
    labelled = sum(tally.get("labelled", 0) for tally in summary.values())
    print(f"{labelled} frames labelled in {sum('labelled' in t for t in summary.values())} traces")
    for outcome in ("skipped", "failed"):
        affected = {name: tally[outcome] for name, tally in summary.items() if outcome in tally}
        print(f"{len(affected)} traces {outcome}: {json.dumps(affected, indent=1)}")


if __name__ == "__main__":
    main()
