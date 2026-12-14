#!/bin/bash
# One Slurm array task = one line of the sweep file: "<config> <algo> <seed>".
#   sbatch --array=1-N carc/jobs/train_array.sh carc/sweeps/main.txt
#SBATCH --job-name=tau-train
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a40|a100|l40s
#SBATCH --time=07:00:00
#SBATCH --output=logs/train_%A_%a.log
set -eo pipefail
SWEEP="${1:?usage: sbatch --array=1-N carc/jobs/train_array.sh <sweep file>}"
read -r CONFIG ALGO SEED < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$SWEEP")
echo "[job] $SLURM_JOB_ID.$SLURM_ARRAY_TASK_ID on $(hostname): $CONFIG $ALGO seed=$SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
source carc/env.sh
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python scripts/train.py --config "$CONFIG" --algo "$ALGO" --seed "$SEED" --output_root "${RUNS_DIR:-runs}" ${EXTRA_ARGS:-}
