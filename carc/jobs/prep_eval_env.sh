#!/bin/bash
# CPU job: an eval-only environment for models newer than the training pin (Qwen3 needs
# transformers >= 4.51; training stays on 4.48 / TRL 0.15.2). It is a venv layered on the
# training env, so torch, bfcl-eval and tau_rlvr are shared and only transformers differs.
#SBATCH --job-name=tau-prep-eval
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/prep_eval_env_%j.log
set -eo pipefail
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
source carc/env.sh
EVAL_ENV="$TAU_ROOT/env-eval"
[[ -x "$EVAL_ENV/bin/python" ]] || python -m venv --system-site-packages "$EVAL_ENV"
"$EVAL_ENV/bin/python" -m pip install -q "transformers==4.51.3"
"$EVAL_ENV/bin/python" -c "import transformers, torch, bfcl_eval, tau_rlvr; print('eval env: transformers', transformers.__version__, '| torch', torch.__version__)"
"$EVAL_ENV/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"
