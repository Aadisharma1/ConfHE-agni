#!/usr/bin/env bash
# This entry point also runs from a pipe, before a checkout exists.
set -euo pipefail
url=https://github.com/Aadisharma1/ConfHE-agni.git
repo="$HOME/ConfHE-agni"
logs="$HOME/logs"
mkdir -p "$logs"
for cmd in git nohup flock; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }
done
exec 9>"$logs/confhe-agni.lock"
if ! flock -n 9; then
    echo "ConfHE already running. See $logs/confhe.log"
    exit 0
fi
base=$("${CONDA_EXE:-conda}" info --base) || { echo "Load Conda first." >&2; exit 1; }
[[ -r "$base/etc/profile.d/conda.sh" ]] || { echo "Missing conda.sh in $base" >&2; exit 1; }

export GIT_TERMINAL_PROMPT=0
if [[ ! -e "$repo" ]]; then
    git clone --quiet --branch main "$url" "$repo"
else
    origin=$(git -C "$repo" config --get remote.origin.url)
    if [[ "${origin,,}" != "${url,,}" || $(git -C "$repo" branch --show-current) != main ]]; then
        echo "Unexpected repository or branch in $repo. Leaving it untouched." >&2
        exit 1
    fi
    git -C "$repo" diff --quiet HEAD -- || { echo "Local edits in $repo. Stopping." >&2; exit 1; }
    git -C "$repo" pull --quiet --ff-only origin main
fi

# The child inherits the lock. Redirect all terminal streams before returning.
log="$logs/confhe-$(date +%Y%m%d-%H%M%S)-$$.log"
ln -sfn "$log" "$logs/confhe.log"
nohup bash "$repo/scripts/launch_agni.sh" auto "$base" </dev/null >"$log" 2>&1 &
pid=$!
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 20 "$log"
    wait "$pid"
    exit
fi
echo "Started ConfHE (PID $pid). Log: $logs/confhe.log"
