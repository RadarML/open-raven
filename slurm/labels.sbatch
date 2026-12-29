#!/bin/bash
#SBATCH --job-name=raven-labels
#SBATCH --partition=cpu
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --output=/data0/projects/open-raven/logs/%x-%j.out
#
# Generates the Tartan* training targets (CPU only):   sbatch slurm/labels.sbatch
# Submit from the repository root. Traces that already have a label file are
# skipped, so a job that ran out of time can simply be submitted again.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# One thread per worker process: the workers are the parallelism.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run prepare_labels.py --config configs/tartanstar.yaml --workers "$SLURM_CPUS_PER_TASK" "$@"
