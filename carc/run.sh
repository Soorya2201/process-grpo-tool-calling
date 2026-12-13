#!/bin/bash
# Drive USC CARC from your laptop: push code, submit Slurm jobs, pull results.
#
#   carc/run.sh setup              # build the conda env on /scratch1 (CPU job, ~20 min)
#   carc/run.sh tests              # test suite + 10-step pilot on one A40 (debug queue)
#   carc/run.sh sweep [file]       # submit a sweep as a job array (default carc/sweeps/main.txt)
#   carc/run.sh status             # your jobs
#   carc/run.sh pull               # copy runs/ and logs/ back (adapters excluded)
#
# Env: CARC_USER (default sv57690), CARC_HOST (discovery.usc.edu), CARC_ACCOUNT (molisch_1429),
#      CARC_DIR (/scratch1/$CARC_USER/tau-rlvr/repo).
# CARC asks for Duo on every new login, so every command reuses one shared SSH
# connection (ControlMaster). Open it once with:  carc/run.sh connect

set -eo pipefail
MODE="${1:-status}"
CARC_USER="${CARC_USER:-sv57690}"
CARC_HOST="${CARC_HOST:-discovery.usc.edu}"
CARC_ACCOUNT="${CARC_ACCOUNT:-molisch_1429}"
CARC_DIR="${CARC_DIR:-/scratch1/$CARC_USER/tau-rlvr/repo}"
REMOTE="$CARC_USER@$CARC_HOST"
cd "$(dirname "$0")/.."
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=24h
          -o ServerAliveInterval=60)
rssh() { ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -lc $(printf %q "cd $CARC_DIR && $*")"; }
RSYNC_SSH="ssh ${SSH_OPTS[*]}"

push() {
    ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p $CARC_DIR/logs $CARC_DIR/runs"
    rsync -az --delete -e "$RSYNC_SSH" --exclude .git/ --exclude .venv/ --exclude runs/ --exclude 'runs_*/' \
        --exclude logs/ --exclude Document/ --exclude __pycache__/ --exclude '*.egg-info/' \
        --exclude .pytest_cache/ --exclude .ruff_cache/ --exclude .DS_Store ./ "$REMOTE:$CARC_DIR/"
    echo "[run] pushed $(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty') -> $CARC_DIR"
}
submit() {   # submit <sbatch args...>
    local commit; commit="$(git rev-parse --short HEAD)$(git diff --quiet || echo '+dirty')"
    rssh "GIT_COMMIT=$commit sbatch --parsable --account=$CARC_ACCOUNT $*"
}

case "$MODE" in
    connect) ssh "${SSH_OPTS[@]}" -fN "$REMOTE" && echo "[run] shared connection open for 24 h" ;;
    setup)   push; submit carc/jobs/setup_env.sh ;;
    tests)   push; submit carc/jobs/gpu_tests.sh ;;
    sweep)
        f="${2:-carc/sweeps/main.txt}"; n="$(grep -c . "$f")"
        push; submit "--array=1-$n" carc/jobs/train_array.sh "$f" ;;
    status)  rssh "squeue -u $CARC_USER -o '%.18i %.10P %.20j %.8T %.10M %.12l %R'" ;;
    pull)
        mkdir -p runs logs
        rsync -az -e "$RSYNC_SSH" --exclude adapter/ --exclude checkpoints/ "$REMOTE:$CARC_DIR/runs/" runs/
        rsync -az -e "$RSYNC_SSH" "$REMOTE:$CARC_DIR/logs/" logs/
        rsync -az -e "$RSYNC_SSH" --exclude adapter/ --exclude checkpoints/ "$REMOTE:$CARC_DIR/runs_pilot/" runs_pilot/ 2>/dev/null || true
        echo "[run] pulled runs/ and logs/" ;;
    *) echo "unknown mode $MODE"; exit 2 ;;
esac
