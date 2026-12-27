#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?Activate the environment before launching}"
mkdir -p "$HOME/logs"
log="$HOME/logs/confhe-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "$log"
exec >>"$log" 2>&1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec 9>"$HOME/logs/confhe-agni.lock"
flock -n 9 || { echo 'Another ConfHE job is active'; exit 1; }
case "${1:-all}" in
    gpu) python -m src.backbone2 --resume ;;
    cpu) bash scripts/run_openfhe_serial.sh --resume ;;
    all)
        python -m src.backbone2 --resume
        bash scripts/run_openfhe_serial.sh --resume
        ;;
    *) echo 'usage: launch_agni.sh [all|gpu|cpu]'; exit 2 ;;
esac
echo 'Completed successfully'
