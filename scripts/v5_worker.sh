#!/usr/bin/env bash
# Internal worker. The launcher provides the activated environment and lock on fd 9.
set -euo pipefail
[[ /proc/$$/fd/9 -ef "$HOME/logs/confhe-agni.lock" ]] || {
    echo "Use scripts/run_agni_v5.sh to launch the audit." >&2
    exit 2
}
stage=build
trap 'rc=$?; if (( rc )); then echo "ConfHE v5 failed during $stage (exit $rc)."; fi' EXIT
echo "Starting ConfHE v5 (PID $$)"
cmake -S fhe/v5 -B build/v5 -DCMAKE_BUILD_TYPE=Release "-DOpenFHE_DIR=$OpenFHE_DIR"
cmake --build build/v5 --target confhe_v5 --parallel 1
stage=pytest
python -m pytest -q
stage=benchmarks
python -m src.v5 "$@"
stage=verification
python scripts/audit_v5.py
echo "ConfHE v5 finished. Verified archive: $HOME/confhe-v5-results.tar.gz"
