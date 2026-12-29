"""Run the v5 audit without a training or download path."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from .experiment import ROOT, atomic, save_json
from .v5_eval import caches, evaluate, MONDRIAN, MARGINAL, GUARDED
from .v5_native import engine, real_parity
from .v5_bench import physical_cpus, thread_counts, protocol_table, scaling
from .reference import search, membership


def fixture():
    checks = []
    for n in (1024, 4096):
        _, hi = search(n)
        checks.append(dict(n=n, warmup=membership(hi, 2, warmup=True), timed=membership(hi, 2)))
    return dict(
        reason="Fixed v4 warmup uses (-0.45,0.45); timed uses (-0.50,-0.33). "
        "Both deterministic. V5 throughput uses identical warmup and timed inputs.",
        checks=checks,
        passed=all(c["warmup"] == "01" and c["timed"] == "11" for c in checks),
    )


def gates(tables, parity, scaling_rows, protocol, reps, expected):
    rows = [v for d in tables for v in d["summary"]]
    mondrian = [v for v in rows if v["method"] == MONDRIAN and not v["non_empty_fallback"]]
    guarded = [v for v in rows if v["method"] == GUARDED]
    secure = [p for p in parity if p["complete"]]
    return {
        "frozen_v4_replay": len(tables) == 6
        and all(
            r["primary_pass"]
            for r in rows
            if r["protocol"] == "v4" and r["method"] == MARGINAL and not r["non_empty_fallback"]
        ),
        "real_encrypted_sets": len(secure) == expected and all(p["parity_pass"] for p in secure),
        "real_encrypted_quantiles": len(secure) == expected and all(p["quantile_pass"] for p in secure),
        "empirical_errors": len(secure) == expected
        and all(
            p["count_pass"] and p["product_pass"] and all(p["score_budget"].values()) for p in secure
        ),
        "binary_fixture": fixture()["passed"],
        "mondrian_worst_class_target": bool(mondrian) and all(r["class_target_pass"] for r in mondrian),
        "mondrian_coverage_and_inflation": bool(mondrian) and all(r["primary_pass"] for r in mondrian),
        "rare_label_guard_worst_class_target": bool(guarded)
        and all(r["class_target_pass"] for r in guarded),
        "rare_label_guard_coverage_and_inflation": bool(guarded)
        and all(r["primary_pass"] for r in guarded),
        "finite_sample_diagnostics": len(tables) == 6
        and all(
            d["beta_binomial"] and {r["protocol"] for r in d["summary"]} == {"v4", "disjoint"}
            for d in tables
        ),
        "marginal_splits_above_reference_lower_bound": all(
            r["below_tolerance"] == 0
            for r in rows
            if r["method"] == MARGINAL and not r["non_empty_fallback"]
        ),
        "forced_nonempty": bool(rows)
        and all(r["empty_set_rate"] == 0 for r in rows if r["non_empty_fallback"]),
        "repeated_protocol": len(protocol) == 12
        and reps >= 10
        and all(p["fp64_parity"] for p in protocol),
        "thread_and_batch_measurements": bool(scaling_rows)
        and reps >= 10
        and all(v["decisions_repeat"] for row in scaling_rows for v in row["results"].values()),
    }


def markdown(audit):
    lines = ["# ConfHE v5 audit", "", *audit["scope"], "", "## Gates", ""]
    for key, ok in audit["gates"].items():
        lines.append(f"- {key} — {'PASS' if ok else 'FAIL'}")
    lines += [
        "",
        audit["binary_fixture"]["reason"],
        "",
        "## Real encrypted replay",
        "",
        "| Cache | Split | Set mismatches / total | Bit mismatches | Max score budget used | Quantile error | Max count error | Max product error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in audit["encrypted"]:
        o, b = p["online"], p["calibration"]
        lines.append(
            f"| {p['dataset']} {p['model']} | {p['split']} | "
            f"{sum(x['set_mismatches'] for x in o)} / {sum(x['patients'] for x in o)} | "
            f"{sum(x['mismatches'] for x in o)} | {p['eps_s_hat']:.4g} | "
            f"{max(x['quantile_error']['max'] for x in b):.4g} | "
            f"{max(x['count_error']['max'] for x in b):.4g} | "
            f"{max(x['product_error_same_threshold']['max'] for x in o):.4g} |"
        )
    lines += [
        "",
        "## Class coverage comparison",
        "",
        "V4 half splits at eps = 0.001. PathMNIST highlights label 7. All DermaMNIST and PneumoniaMNIST labels are shown.",
        "",
        "| Cache | Label | Target | Marginal | Mondrian | Include rare |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for d in audit["evaluations"]:
        for alpha in (0.1, 0.05):
            cols = {
                r["method"]: r
                for r in d["summary"]
                if r["protocol"] == "v4"
                and r["eps_s"] == 0.001
                and r["alpha"] == alpha
                and not r["non_empty_fallback"]
            }
            if not cols:
                continue
            for i in range(len(cols[MARGINAL]["class_counts"])):
                if d["dataset"] == "pathmnist" and i != 7:
                    continue
                rates = [cols[m]["per_class_coverage"][i] for m in (MARGINAL, MONDRIAN, GUARDED)]
                lines.append(
                    f"| {d['dataset']} {d['model']} | {i} | {1 - alpha:.2f} | "
                    + " | ".join("NA" if x is None else f"{x:.4f}" for x in rates)
                    + " |"
                )
    lines += [
        "",
        "## Utility by protocol",
        "",
        "FP64. Pooled held-out appearances. Nonempty accuracy is true-label inclusion conditional on a nonempty set. "
        "The JSON also reports singleton and top-1 accuracy, class counts, both error budgets and all fallback labels.",
        "",
    ]
    for d in audit["evaluations"]:
        lines += [
            f"### {d['dataset']} {d['model']}",
            "",
            "| Protocol | Method | Alpha | eps | Force | Coverage | Worst | Size | Inflation % | Empty | Nonempty acc | Multi | Misses / splits | Expected misses* | Below 5% limit* | Utility |",
            "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in d["summary"]:
            acc = r["non_empty_selective_accuracy"]
            lines.append(
                f"| {r['protocol']} | {r['method']} | {r['alpha']} | {r['eps_s']} | "
                f"{r['non_empty_fallback']} | {r['coverage']:.4f} | {r['worst_class_coverage']:.4f} | "
                f"{r['mean_set_size']:.4f} | {r['inflation_pct']:.2f} | {r['empty_set_rate']:.4f} | "
                f"{'NA' if acc is None else format(acc, '.4f')} | {r['multi_label_rate']:.4f} | "
                f"{r['below_target']}/{r['splits']} | {r['expected_misses_reference']:.2f} | "
                f"{r['below_tolerance']} | {'PASS' if r['primary_pass'] else 'FAIL'} |"
            )
        lines += [""]
    lines += [
        "## Throughput on real cached inputs",
        "",
        "| Workers | Work | Patients or calibration jobs per ciphertext | Median wave ms | Amortized ms | Units/s | Upload B/unit | Download B/unit |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in audit["scaling"]:
        for key, r in d["results"].items():
            lines.append(
                f"| {r['workers']} | {key} | {r['queries_per_ciphertext']} | {r['wave_ms']['median']:.2f} | "
                f"{r['amortized_ms']['median']:.2f} | {r['throughput_per_second']['median']:.3f} | "
                f"{r['upload_per_query']:.2f} | {r['download_per_query']:.2f} |"
            )
    lines += [
        "",
        "## Original two-party synthetic protocol",
        "",
        "| Classes | n | Mode | Reps | Median ms | p95 ms | Setup eval keys B | Upload B | Download B | Peak RSS B |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in audit["protocol"]:
        lines.append(
            f"| {r['classes']} | {r['n']} | {r['mode']} | {r['reps']} | {r['latency_ms']['median']:.2f} | "
            f"{r['latency_ms']['p95']:.2f} | {r['eval_key_bytes']} | {r['upload_bytes']['median']} | "
            f"{r['download_bytes']['median']} | {r['peak_rss_bytes']} |"
        )
    return "\n".join(lines) + "\n"


def publish(root, audit, tables, archive):
    files = [root / "v5_audit.json", root / "v5_summary.md"]
    save_json(files[0], audit)
    with atomic(files[1]) as tmp:
        tmp.write_text(markdown(audit), encoding="utf8")
    for d in tables:
        table = root / "v5" / f"{d['dataset']}_{d['model']}.json"
        save_json(table, d)
        files.append(table)
    with atomic(archive) as tmp:
        with tarfile.open(tmp, "w:gz") as tar:
            for path in files:
                info = tarfile.TarInfo(str(path.relative_to(root).as_posix()))
                info.size = path.stat().st_size
                with path.open("rb") as f:
                    tar.addfile(info, f)
        with tarfile.open(tmp, "r:gz") as tar:
            if tar.getnames() != [p.relative_to(root).as_posix() for p in files]:
                raise RuntimeError("Unexpected archive contents")
            for entry in tar:
                data = tar.extractfile(entry).read()
                if entry.name.endswith(".json"):
                    json.loads(data)


def cached(path, make):
    if not path.exists():
        save_json(path, make())
    else:
        print("Resuming", path.name, flush=True)
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint(all_caches, binary, args, cpus):
    h = hashlib.sha256()
    for file in [binary, *sorted((ROOT / "src").rglob("*.py"))]:
        h.update(file.read_bytes())
    for c in all_caches:
        h.update(c.z.tobytes())
        h.update(c.labels.tobytes())
        h.update(repr((c.tag, c.temperature, c.scale, c.clip, c.baseline)).encode())
    h.update(repr((args.reps, args.folds, cpus, os.uname().nodename)).encode())
    return h.hexdigest()[:20]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--native-splits", type=int, choices=range(1, 21), default=1)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument(
        "--cache-root", type=Path, default=Path(os.environ.get("CONFHE_CACHE", ROOT / "results"))
    )
    args = p.parse_args()
    if args.reps < 1 or not 2 <= args.folds <= 624:
        p.error("Require positive --reps and 2 to 624 folds")
    data = caches(args.cache_root)
    if args.preflight:
        print("Verified six real caches. No training or downloads.")
        return
    binary = ROOT / "build/v5/confhe_v5"
    cpus = physical_cpus()
    root = ROOT / "results"
    checkpoint = root / ".v5-work" / fingerprint(data, binary, args, cpus)
    tables, parity, scaling_rows = [], [], []
    for cache in data:
        print("Evaluating", cache.tag, flush=True)
        tables.append(cached(checkpoint / (cache.tag + ".json"), lambda: evaluate(cache, args.folds)))
    # Reuse the same evaluation keys across the real parity runs.
    with engine(binary, cpus[:1]) as (setup, run):
        for split in range(args.native_splits):
            for cache in data:
                print("Encrypted replay", cache.tag, split, flush=True)
                path = checkpoint / f"parity_{cache.tag}_{split}.json"
                parity.append(cached(path, lambda: real_parity(cache, split, run)))
                latest = parity[-1]
                print(
                    "Decision parity:",
                    latest["parity_pass"],
                    "eps_s_hat:",
                    latest["eps_s_hat"],
                    flush=True,
                )
    protocol_dir = checkpoint / "loopback"
    protocol_dir.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            "taskset",
            "-c",
            str(cpus[0]),
            sys.executable,
            "-m",
            "src.serial",
            "--resume",
            "--reps",
            str(args.reps),
            "--output",
            str(protocol_dir),
        ],
        env=dict(os.environ, CONFHE_HOST_LOG=os.devnull, OMP_NUM_THREADS="1"),
        check=True,
    )
    raw = json.loads((protocol_dir / "openfhe_serial.json").read_text())
    protocol = protocol_table(raw, args.reps)
    for threads in thread_counts(cpus):
        scaling_rows.append(
            cached(
                checkpoint / f"omp_{threads}.json",
                lambda: scaling(binary, data[0], cpus[:threads], args.reps),
            )
        )
    audit = dict(
        scope=[
            "Real cached logits, owner-computed calibration scores, encrypted polynomial counts and online products. "
            "The trusted audit owner decrypts counts and products. EMP privacy and network costs belong only to the separate synthetic loopback results.",
            "Measured CKKS errors cover these executions only. No uniform noise bound is claimed. "
            "eps_s_hat is the next float above the sum of maximum calibration-score and online-difference errors.",
            "V4 uses 20 overlapping half splits. Disjoint folds share calibration data. "
            "* Beta-binomial values are exact for continuous i.i.d. marginal rank scores only. They are descriptive references for other methods.",
            "UnderCovGap is the worst positive shortfall. CovGap is the mean absolute class deviation from target. "
            "Classes with too few calibration samples use marginal thresholds without a class guarantee. The guarded variant includes such labels unconditionally.",
            "OpenMP parallelizes independent encrypted jobs. Latencies include local serialization and exclude setup and network. "
            "One warmup wave is excluded. Setup bytes are separate from per-request payloads.",
        ],
        reps=args.reps,
        folds=args.folds,
        native_splits=args.native_splits,
        setup=setup,
        binary_fixture=fixture(),
        gates=gates(tables, parity, scaling_rows, protocol, args.reps, len(data) * args.native_splits),
        evaluations=[{k: v for k, v in d.items() if k != "splits"} for d in tables],
        encrypted=parity,
        protocol=protocol,
        scaling=scaling_rows,
    )
    archive = Path.home() / "confhe-v5-results.tar.gz"
    publish(root, audit, tables, archive)
    print(json.dumps(audit["gates"], indent=2))
    print("Completed. See results/v5_summary.md and", archive)


if __name__ == "__main__":
    main()
