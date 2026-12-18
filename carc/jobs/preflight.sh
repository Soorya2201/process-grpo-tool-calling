#!/bin/bash
# Gate for a sweep: tests, a look at sampled rollouts, then short pilots of the two
# trainer paths (scalar and token-level advantages). scripts/preflight.py fails the job
# if a pilot shows no learning signal, mostly unparseable samples, or would not fit the
# time limit; the sweep is submitted with --dependency=afterok on this job.
#SBATCH --job-name=tau-preflight
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gpus-per-task=1
#SBATCH --constraint=a40|a100|l40s
#SBATCH --time=01:30:00
#SBATCH --output=logs/preflight_%j.log
set -eo pipefail
CONFIG="${1:-configs/bfcl_qwen1.5b.yaml}"
STEPS="${PILOT_STEPS:-12}"
nvidia-smi --query-gpu=name,memory.total --format=csv
source carc/env.sh
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
python -m pytest -q
python scripts/inspect_rollouts.py --config "$CONFIG" --n_prompts 8
OUT="runs_pilot/$SLURM_JOB_ID"
for algo in binary_grpo process_grpo; do
    python scripts/train.py --config "$CONFIG" --algo "$algo" --seed 0 --max_steps "$STEPS" --no_eval \
        --output_root "$OUT"
done
python scripts/preflight.py --config "$CONFIG" --pilots "$OUT"/* --limit_hours "${LIMIT_HOURS:-7}"
