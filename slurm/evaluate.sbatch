#!/bin/bash
#SBATCH --job-name=raven-eval
#SBATCH --partition=batch
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --output=/data0/projects/open-raven/logs/%x-%j.out
#
# Evaluates a run on the test split:   sbatch slurm/evaluate.sbatch [run-name] [evaluate.py options]
# Submit from the repository root.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,utilization.gpu,memory.used \
    --format=csv,noheader -l "${GPU_LOG_PERIOD:-300}" &
trap 'kill $!' EXIT

uv run evaluate.py --run "/data0/projects/open-raven/runs/${1:-baseline}" --figures 24 "${@:2}"
