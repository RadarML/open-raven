#!/bin/bash
#SBATCH --job-name=raven-sweep
#SBATCH --partition=batch
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --output=/data0/projects/open-raven/logs/%x-%A_%a.out
#
# Short single-GPU runs (50k iterations) that each change one thing against
# the paper's setup, as a job array with one task per row of RUNS:
#
#   sbatch --array=0-4%8 slurm/sweep.sbatch    # seeds and ablations
#   sbatch --array=5-7%8 slurm/sweep.sbatch    # Tartan*-specific variants
#
# Submit from the repository root. Each task is a train.sbatch run (see there),
# so a task that hit its time limit continues when it is submitted again.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

COMMON="meta.steps=50000 meta.seed=1"
RUNS=(
    "sweep-base-s1|"
    "sweep-base-s2|meta.seed=2"
    "sweep-no-background|data.background=false"
    "sweep-global-norm|model.input_norm=global"
    "sweep-no-calibration|meta.calibration_frames=0"
    "sweep-beams|model.front_end=beams"
    "sweep-wide-targets|grid.det_radius=[1,22]"
    "sweep-beams-wide|model.front_end=beams grid.det_radius=[1,22]"
)
IFS='|' read -r NAME OVERRIDES <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"

# Later overrides win, so a row can replace the common seed.
# shellcheck disable=SC2086  # the overrides are separate words
bash slurm/train.sbatch "$NAME" $COMMON $OVERRIDES
