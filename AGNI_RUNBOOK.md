# ConfHE on Agni

On an allocated sm_120 GPU node with Conda, Git and curl available, run this command from any directory.

```bash
curl -fsSL https://raw.githubusercontent.com/Aadisharma1/ConfHE-agni/main/agni.sh | bash
```

Wait for `Started ConfHE` before disconnecting. The GPU allocation must survive logout. The launcher uses nohup and prevents duplicate launches.

Run the same command to resume. It clones or fast-forwards `~/ConfHE-agni`, prepares the Conda environment, runs native smoke checks and pytest, then runs DenseNet-121 and all serial benchmarks. A failed stage stops the run.

```bash
tail -f ~/logs/confhe.log
```

Results are in `~/ConfHE-agni/results/`. Datasets default to `~/data/medmnist`.
