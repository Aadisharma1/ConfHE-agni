# ConfHE v4 on Agni
On an allocated sm_120 GPU node with Bash, Conda and private GitHub access, keep the allocation active.
```bash
git clone https://github.com/aadisharma1/ConfHE-agni.git
cd ConfHE-agni
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n confhe-agni -c conda-forge python=3.12 pip
conda activate confhe-agni
export DATA_DIR="$HOME/data/medmnist"
mkdir -p "$HOME/logs" "$DATA_DIR"
if bash scripts/setup_agni.sh >"$HOME/logs/confhe-setup.log" 2>&1 && python -m pytest -q; then
  nohup bash scripts/launch_agni.sh all </dev/null >"$HOME/logs/confhe-launch.log" 2>&1 &
  sleep 1
  tail -f "$(cat "$HOME/logs/confhe-launch.log")"
fi
```
Only launch after setup and tests succeed. Repeat the nohup command to resume. Use gpu or cpu instead of all for one stage.
Default CPU is the first allowed core. Set PINNED_CORE to override. CPU follows GPU to avoid contention.
Outputs under results/ include backbone2_summary.{json,md}, openfhe_serial.{json,csv} and openfhe_parties.csv.
