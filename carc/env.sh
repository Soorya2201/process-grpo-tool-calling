#!/bin/bash
# Environment for tau-rlvr on USC CARC Discovery. Everything heavy lives on /scratch1.
#
#   bash carc/env.sh     # create the conda env and install the package (run inside carc/jobs/setup_env.sh)
#   source carc/env.sh   # load modules and activate it (what the Slurm jobs do)
#
# Overridable: TAU_ENV_PREFIX (default /scratch1/$USER/tau-rlvr/env), HF_HOME, PIP_CACHE_DIR.

export TAU_ROOT="${TAU_ROOT:-/scratch1/${USER}/tau-rlvr}"
export TAU_ENV_PREFIX="${TAU_ENV_PREFIX:-$TAU_ROOT/env}"
export HF_HOME="${HF_HOME:-$TAU_ROOT/hf_cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$TAU_ROOT/cache/pip}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$TAU_ROOT/cache/conda_pkgs}"
export TMPDIR="${TAU_TMPDIR:-$TAU_ROOT/tmp}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TMPDIR"

module load conda/25.11.0 >/dev/null 2>&1 || module load conda
eval "$(conda shell.bash hook)"

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then         # sourced: activate
    while [[ "${CONDA_SHLVL:-0}" -gt 0 ]]; do conda deactivate; done
    conda activate "$TAU_ENV_PREFIX" || { echo "[env] no env at $TAU_ENV_PREFIX; run carc/jobs/setup_env.sh" >&2; exit 1; }
    hash -r
    echo "[env] $(python --version) at $(command -v python); HF_HOME=$HF_HOME"
    return 0
fi

set -eo pipefail                                     # executed: create
[[ -d "$TAU_ENV_PREFIX/conda-meta" ]] || conda create -y -p "$TAU_ENV_PREFIX" python=3.11
conda activate "$TAU_ENV_PREFIX"
rm -f "$TAU_ENV_PREFIX/.setup_ok"
export PIP_RETRIES=10 PIP_TIMEOUT=120 PIP_PREFER_BINARY=1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -c carc/constraints.txt -e ".[train,cuda,dev,bench]"
python -c "import torch, trl, peft, bitsandbytes; print('torch', torch.__version__, torch.version.cuda, '| trl', trl.__version__, '| peft', peft.__version__)"
python -c "from bfcl_eval.eval_checker.eval_runner import _evaluate_single_ast_entry; print('bfcl-eval OK')"
touch "$TAU_ENV_PREFIX/.setup_ok"
echo "[env] ready: $TAU_ENV_PREFIX"
