#!/usr/bin/env bash
# Rerun the cached Agni study. No model initialization, installation, or downloads.
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results "$HOME/logs"
detach=0
if [[ ${1:-} == --detach ]]; then
    detach=1
    shift
fi
exec 9>>"$HOME/logs/confhe-agni.lock"
flock -n 9 || { echo 'Another ConfHE run is active.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ ${CONDA_DEFAULT_ENV:-} != confhe-agni ]]; then
    conda_exe="${CONDA_EXE:-conda}"
    for path in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "$HOME/miniforge3/bin/conda"; do
        if ! command -v "$conda_exe" >/dev/null && [[ -x "$path" ]]; then conda_exe="$path"; fi
    done
    base=$("$conda_exe" info --base)
    source "$base/etc/profile.d/conda.sh"
    conda activate confhe-agni
fi
# Conda activation hooks can legitimately test unset shell variables.
set -u
export LD_LIBRARY_PATH="$HOME/.local/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m src.v5 --preflight "$@"
of_dir="${OpenFHE_DIR:-}"
for candidate in "$HOME/.local/lib/OpenFHE" "$CONDA_PREFIX/lib/OpenFHE" /usr/local/lib/OpenFHE /usr/lib/OpenFHE; do
    if [[ -z "$of_dir" && -f "$candidate/OpenFHEConfig.cmake" ]]; then of_dir="$candidate"; fi
done
if [[ ! -f "$of_dir/OpenFHEConfig.cmake" ]]; then
    echo 'Missing OpenFHE 1.6.1. Set OpenFHE_DIR to the existing CMake package directory.' >&2
    exit 2
fi
for path in "$HOME/.local/bin/confhe_quantile" "$HOME/.local/bin/confhe_2pc" build/manifest.json; do
    [[ -s "$path" ]] || { echo "Missing v4 protocol artifact $path. Restore the original Agni build." >&2; exit 2; }
done
export OpenFHE_DIR="$of_dir"
for cmd in cmake taskset; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 2; }
done
if (( ! detach )); then
    exec bash scripts/v5_worker.sh "$@"
fi
command -v nohup >/dev/null || { echo 'Missing nohup' >&2; exit 2; }
log="$HOME/logs/v5.log"
# The worker inherits the open lock, but none of the SSH terminal streams.
nohup bash scripts/v5_worker.sh "$@" </dev/null >>"$log" 2>&1 &
pid=$!
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 20 "$log" >&2
    wait "$pid"
    exit
fi
echo "Started ConfHE v5 (PID $pid). Log: $log"
