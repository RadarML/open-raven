#!/bin/bash
#SBATCH --job-name=raven-train
#SBATCH --partition=batch
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --output=/data0/projects/open-raven/logs/%x-%j.out
#
# Trains RAVEN on one GPU:   sbatch slurm/train.sbatch [run-name] [Hydra overrides]
# Submit from the repository root. The run goes to
# /data0/projects/open-raven/results/raven/<run-name> (`meta.results` and
# `meta.name` in configs/default.yaml) and continues from its last checkpoint
# if there is one, so a job that hit its time limit can be submitted again.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

VERSION="${1:-baseline}"
RESUME=()
if [ -f "/data0/projects/open-raven/results/raven/$VERSION/checkpoints/last.ckpt" ]; then
    RESUME=(meta.resume=true "~hydra.callbacks.prevent_overwrite")
fi

# Record the GPU's utilisation next to the training log: the cluster cancels
# jobs whose GPU is busy less than half of the time.
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,utilization.gpu,memory.used \
    --format=csv,noheader -l "${GPU_LOG_PERIOD:-300}" &
trap 'kill $!' EXIT

uv run train.py meta.version="$VERSION" "${RESUME[@]}" "${@:2}"
