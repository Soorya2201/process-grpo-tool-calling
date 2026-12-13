#!/bin/bash
# Full test suite on a GPU node, plus a short training + BFCL pilot for timing.
#SBATCH --job-name=tau-tests
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a40|a100|l40s
#SBATCH --time=01:00:00
#SBATCH --output=logs/gpu_tests_%j.log
set -eo pipefail
nvidia-smi
source carc/env.sh
export HF_HUB_OFFLINE=1
python -m pytest -q
# Pilot: 20 GRPO steps + BFCL on 20 entries per category, to time a step and check the pipeline.
python scripts/train.py --config configs/bfcl_qwen1.5b.yaml --algo process_grpo --seed 0 --max_steps 20 \
    --bfcl_limit 20 --output_root runs_pilot
