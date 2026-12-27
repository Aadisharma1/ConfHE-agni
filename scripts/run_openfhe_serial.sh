#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_LIBRARY_PATH="$HOME/.local/lib:${CONDA_PREFIX:?}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p results
export CONFHE_HOST_LOG="$PWD/results/host-$(date +%Y%m%d-%H%M%S).log"
{ lscpu; uptime; free -h; } | tee "$CONFHE_HOST_LOG"
core=${PINNED_CORE:-$(python -c 'import os; print(min(os.sched_getaffinity(0)))')}
python - "$core" <<'PY'
import os, sys, psutil
if int(sys.argv[1]) not in os.sched_getaffinity(0):
    sys.exit('Requested core is outside this allocation')
memory = psutil.virtual_memory()
if memory.free < 24 * 2**30:
    print('WARNING: less than 24 GiB completely free')
if memory.available < 24 * 2**30:
    sys.exit('Insufficient available RAM (<24 GiB)')
if os.getloadavg()[0] >= 0.75 * psutil.cpu_count():
    print('WARNING: high host load. Mark this run as contended.', flush=True)
PY
exec taskset -c "$core" python -m src.serial "$@"
