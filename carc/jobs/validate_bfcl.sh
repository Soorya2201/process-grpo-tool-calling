#!/bin/bash
# GPU job: our BFCL pipeline on a leaderboard model, compared with its published scores.
#SBATCH --job-name=tau-validate
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a40|a100|l40s
#SBATCH --time=03:00:00
#SBATCH --output=logs/validate_bfcl_%j.log
set -eo pipefail
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
source carc/env.sh
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
"$TAU_ROOT/env-eval/bin/python" scripts/validate_bfcl.py --model "$MODEL" --out "runs/harness_validation/$(basename "$MODEL").md"
