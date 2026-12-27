#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export DATA_DIR="${DATA_DIR:-$HOME/data/medmnist}"
if [[ ${1:-} == auto ]]; then
    # agni.sh already acquired the lock and redirected this process under nohup.
    trap 'echo "ConfHE failed at line $LINENO (exit $?)"' ERR
    echo "Preparing ConfHE $(git rev-parse --short HEAD) on $(hostname)"
    source "${2:?Missing Conda base}/etc/profile.d/conda.sh"
    if ! conda activate confhe-agni 2>/dev/null; then
        conda create -y -n confhe-agni --override-channels -c conda-forge python=3.12 pip
        conda activate confhe-agni
    fi
    mkdir -p "$DATA_DIR"
    echo "Installing dependencies and checking CUDA and native binaries"
    bash scripts/setup_agni.sh
    echo "Running regression tests"
    python -m pytest -q
    set -- all
else
    : "${CONDA_PREFIX:?Activate the environment before launching}"
    mkdir -p "$HOME/logs"
    log="$HOME/logs/confhe-$(date +%Y%m%d-%H%M%S)-$$.log"
    echo "$log"
    exec >>"$log" 2>&1
    exec 9>"$HOME/logs/confhe-agni.lock"
    flock -n 9 || { echo 'Another ConfHE job is active'; exit 1; }
fi
set -u
case "${1:-all}" in
    gpu) python -m src.backbone2 --resume ;;
    cpu) bash scripts/run_openfhe_serial.sh --resume ;;
    all)
        echo "Running DenseNet-121 and frozen conformal evaluation"
        python -m src.backbone2 --resume
        echo "Running serial OpenFHE benchmarks"
        bash scripts/run_openfhe_serial.sh --resume
        ;;
    *) echo 'usage: launch_agni.sh [all|gpu|cpu]'; exit 2 ;;
esac
echo 'Completed successfully'
