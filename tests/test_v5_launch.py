"""Linux launch lifecycle tests use stand-ins for the long-running compute stages."""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time

import pytest

from scripts.audit_v5 import PAIRS, CLASSES, verify


def wait_for(check):
    deadline = time.monotonic() + 8
    while not check():
        if time.monotonic() > deadline:
            pytest.fail("Timed out waiting for the detached worker")
        time.sleep(0.05)


@pytest.mark.skipif(sys.platform != "linux", reason="Agni uses Linux flock and nohup")
def test_detached_run(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("run_agni_v5.sh", "v5_worker.sh"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / name, scripts / name)
    prefix = tmp_path / ".local"
    commands = prefix / "bin"
    commands.mkdir(parents=True)
    for name in ("confhe_quantile", "confhe_2pc"):
        (commands / name).write_text("test")
    (prefix / "OpenFHEConfig.cmake").touch()
    (tmp_path / "build").mkdir()
    (tmp_path / "build/manifest.json").write_text("{}")
    for name, body in {
        "cmake": "exit 0",
        "python": """
echo "$*" >> stages
if [[ "$*" == *--preflight* ]]; then exit "$PREFLIGHT"; fi
if [[ "$*" == "-m src.v5 --reps 10" ]]; then
    echo "$PPID" > running
    for i in {1..150}; do
        if [[ -e release ]]; then exit 0; fi
        sleep .05
    done
    exit 9
fi
if [[ "$*" == scripts/audit_v5.py ]]; then exit "$AUDIT"; fi
""",
    }.items():
        path = commands / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)

    def launch(preflight=0, audit=0):
        env = dict(
            os.environ,
            HOME=str(tmp_path),
            CONDA_PREFIX=str(prefix),
            CONDA_DEFAULT_ENV="confhe-agni",
            PATH=f"{commands}:/usr/bin:/bin",
            OpenFHE_DIR=str(prefix),
            PREFLIGHT=str(preflight),
            AUDIT=str(audit),
        )
        return subprocess.run(
            ["bash", "scripts/run_agni_v5.sh", "--detach", "--reps", "10"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=6,
        )

    assert launch(preflight=8).returncode == 8
    log = tmp_path / "logs/v5.log"
    assert not log.exists()
    first = launch()
    assert first.returncode == 0 and "Started ConfHE v5" in first.stdout
    wait_for(lambda: (tmp_path / "running").exists())
    pid = int((tmp_path / "running").read_text())
    os.kill(pid, signal.SIGHUP)
    duplicate = launch()
    assert duplicate.returncode and "Another ConfHE" in duplicate.stderr
    (tmp_path / "release").touch()
    wait_for(lambda: "Verified archive" in log.read_text())
    assert (tmp_path / "stages").read_text().splitlines()[-1] == "scripts/audit_v5.py"
    retry = launch(audit=7)
    assert retry.returncode == 7 and "failed during verification" in retry.stderr
    assert log.read_text().count("Verified archive") == 1


def test_archive_verification(tmp_path):
    (tmp_path / "v5").mkdir()
    report = dict(
        folds=2,
        reps=10,
        native_splits=1,
        evaluations=[],
        encrypted=[],
        protocol=[{"reps": 10}] * 12,
        gates={"real_encrypted_sets": False},
        scaling=[
            {"results": {k: {"reps": 10} for k in ("calibration", "online_single", "online_batch")}}
        ],
    )
    for d, m in PAIRS:
        summary = dict(dataset=d, model=m)
        report["evaluations"].append(summary)
        splits = [dict(protocol=p, split=i) for p, n in (("v4", 20), ("disjoint", 2)) for i in range(n)]
        (tmp_path / f"v5/{d}_{m}.json").write_text(json.dumps(dict(summary, splits=splits)))
        rows = [
            dict(alpha=a, eps_s=e, method=t, patients=1, bits=CLASSES[d], mismatches=1, set_mismatches=1)
            for a in (0.1, 0.05)
            for e in (0.0001, 0.001)
            for t in ("signed_pairwise_df", "signed_pairwise_mondrian")
        ]
        report["encrypted"].append(
            dict(
                summary,
                complete=True,
                split=0,
                n_test=1,
                calibration=[{}],
                online=rows,
                parity_pass=False,
            )
        )
    archive = tmp_path / "bundle.tar.gz"
    (tmp_path / "v5_summary.md").write_text("study")

    def bundle():
        (tmp_path / "v5_audit.json").write_text(json.dumps(report))
        with tarfile.open(archive, "w:gz") as tar:
            for p in tmp_path.rglob("*"):
                if p.suffix in (".json", ".md"):
                    tar.add(p, arcname=p.relative_to(tmp_path).as_posix())

    bundle()
    assert verify(tmp_path, archive) == ["real_encrypted_sets"]
    (tmp_path / "v5_summary.md").write_text("changed")
    with pytest.raises(ValueError, match="stale"):
        verify(tmp_path, archive)
    report["encrypted"][0]["online"].pop()
    bundle()
    with pytest.raises(ValueError, match="Missing calibration"):
        verify(tmp_path, archive)
