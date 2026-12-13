#!/bin/bash
# Full test suite on a GPU node (debug queue), plus a 10-step training pilot for timing.
#SBATCH --job-name=tau-tests
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=a40:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/gpu_tests_%j.log
set -eo pipefail
nvidia-smi
source carc/env.sh
export HF_HUB_OFFLINE=1
python -m pytest -q
python scripts/train.py --config configs/qwen1.5b.yaml --algo process_grpo --seed 0 --max_steps 10 \
    --output_root runs_pilot
