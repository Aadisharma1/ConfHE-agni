"""Verify the finished v5 bundle without loading models or contacting a server."""

import json
from pathlib import Path
import tarfile

CLASSES = {"pathmnist": 9, "dermamnist": 7, "pneumoniamnist": 2}
PAIRS = {(d, m) for d in CLASSES for m in ("resnet18", "densenet121")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, archive):
    tables = {f"v5/{d}_{m}.json" for d, m in PAIRS}
    expected = tables | {"v5_audit.json", "v5_summary.md"}
    with tarfile.open(archive, "r:gz") as tar:
        entries = tar.getmembers()
        require(
            len(entries) == len(expected) and {e.name for e in entries} == expected,
            "Missing, duplicate or unexpected archive files",
        )
        for e in entries:
            require(
                e.isfile() and tar.extractfile(e).read() == (root / e.name).read_bytes(),
                f"Invalid or stale archive entry: {e.name}",
            )
    audit = json.loads((root / "v5_audit.json").read_bytes())
    summaries = {(r["dataset"], r["model"]): r for r in audit["evaluations"]}
    require(set(summaries) == PAIRS and len(audit["evaluations"]) == 6, "Missing cached evaluations")
    for (d, m), summary in summaries.items():
        table = json.loads((root / f"v5/{d}_{m}.json").read_bytes())
        splits = table.pop("splits")
        require(table == summary, f"Inconsistent table for {d} {m}")
        for protocol, count in (("v4", 20), ("disjoint", audit["folds"])):
            require(
                {r["split"] for r in splits if r["protocol"] == protocol} == set(range(count)),
                f"Missing {protocol} splits for {d} {m}",
            )
    parity = audit["encrypted"]
    jobs = {(d, m, i) for d, m in PAIRS for i in range(audit["native_splits"])}
    require(
        len(parity) == len(jobs) and {(p["dataset"], p["model"], p["split"]) for p in parity} == jobs,
        "Incomplete encrypted replay",
    )
    grid = {
        (a, e, method)
        for a in (0.1, 0.05)
        for e in (0.0001, 0.001)
        for method in ("signed_pairwise_df", "signed_pairwise_mondrian")
    }
    for p in parity:
        rows = p["online"]
        require(
            p["complete"]
            and p["calibration"]
            and len(rows) == len(grid)
            and {(r["alpha"], r["eps_s"], r["method"]) for r in rows} == grid,
            "Missing calibration or online settings",
        )
        require(
            all(
                r["patients"] == p["n_test"] > 0 and r["bits"] == r["patients"] * CLASSES[p["dataset"]]
                for r in rows
            ),
            "Partial encrypted test set",
        )
        require(
            p["parity_pass"] == all(r["mismatches"] == r["set_mismatches"] == 0 for r in rows),
            "Parity flag disagrees with mismatch counts",
        )
    protocol = audit["protocol"]
    require(
        len(protocol) == 12 and all(r["reps"] == audit["reps"] for r in protocol),
        "Incomplete loopback timings",
    )
    require(
        audit["scaling"]
        and all(
            set(s["results"]) == {"calibration", "online_single", "online_batch"}
            and all(r["reps"] == audit["reps"] for r in s["results"].values())
            for s in audit["scaling"]
        ),
        "Incomplete thread or batch timings",
    )
    gates = audit["gates"]
    require(
        gates["real_encrypted_sets"] == all(p["parity_pass"] for p in parity),
        "Aggregate parity gate disagrees with encrypted replay",
    )
    return sorted(k for k, ok in gates.items() if not ok)


if __name__ == "__main__":
    failed = verify(
        Path(__file__).resolve().parents[1] / "results", Path.home() / "confhe-v5-results.tar.gz"
    )
    print("Archive audit passed. Failed study gates:", ", ".join(failed) or "none")
