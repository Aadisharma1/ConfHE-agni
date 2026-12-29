"""Protocol timings and separate, trusted-owner OpenMP throughput experiments."""

import os
from pathlib import Path
import numpy as np
from .serial import stats
from .v5_native import plans, calibration, online, capacity, engine
from .v5_eval import thresholds
from .confhe.v4 import conservative_quantile_v4


def describe(values):
    x = np.array(values, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid samples")
    p25, p75 = np.percentile(x, [25, 75])
    return dict(stats(x.tolist()), iqr=float(p75 - p25), min=float(x.min()), max=float(x.max()))


def physical_cpus():
    cores = {}
    for i in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{i}/topology")
        key = tuple((topology / n).read_text().strip() for n in ("physical_package_id", "core_id"))
        cores.setdefault(key, i)
    return list(cores.values())


def thread_counts(cpus):
    if not cpus:
        raise ValueError("Empty CPU allocation")
    return sorted({min(len(cpus), n) for n in (1, 4, 8, 16)})


def benchmark(run, job, n, workers, reps):
    if reps < 1:
        raise ValueError("Positive repetitions required")

    # Input is identical in the warmup and each timed wave. Encryption randomness stays fresh.
    def decisions(r):
        return r["hi"] if job[0] == "C" else (np.asarray(r["values"]) >= 0.5).tolist()

    warm = decisions(run(job, workers))
    records = [run(job, workers) for _ in range(reps)]
    if any(r["workers"] != workers for r in records):
        raise RuntimeError("OpenMP team size mismatch")
    latency = [v for r in records for v in r["latency_ms"]]
    wall = [r["wall_ms"] for r in records]
    up, down = (records[0][f] for f in ("upload", "download"))
    return dict(
        workers=workers,
        reps=reps,
        warmup_waves=1,
        queries_per_ciphertext=n,
        decisions_repeat=all(decisions(r) == warm for r in records),
        latency_ms=describe(latency),
        he_ms=describe([v for r in records for v in r["he_ms"]]),
        wave_ms=describe(wall),
        amortized_ms=describe([v / (n * workers) for v in wall]),
        throughput_per_second=describe([1000 * n * workers / v for v in wall]),
        upload_bytes=up,
        download_bytes=down,
        upload_per_query=up / n,
        download_per_query=down / n,
        serialized_bytes_per_second=describe([1000 * (up + down) * workers / v for v in wall]),
        peak_rss_bytes=max(r["peak_rss_bytes"] for r in records),
    )


def scaling(binary, cache, cpus, reps):
    parts, _, z = plans(cache, 0)
    scores, alpha = parts[0]
    hi = conservative_quantile_v4(scores, alpha)["q_hi"]
    k = z.shape[1]
    q = thresholds([hi] * k, k, 0.001)
    batch = min(len(z), capacity(k))
    jobs = [
        ("calibration", calibration([parts[0]]), 1),
        ("online_single", online(z[:1], cache.scale, q), 1),
        ("online_batch", online(z[:batch], cache.scale, q), batch),
    ]
    with engine(binary, cpus) as (setup, run):
        rows = {}
        for name, job, n in jobs:
            print(f"OpenMP {len(cpus)} workers, {name}, {reps} timed waves", flush=True)
            rows[name] = benchmark(run, job, n, len(cpus), reps)
    return dict(
        setup=setup,
        dataset=cache.name,
        model=cache.model,
        n_cal=len(scores),
        alpha=alpha,
        eps_s=0.001,
        results=rows,
    )


def protocol_table(raw, reps):
    # Whitelist numeric fields. Legacy manifests include hostnames and compiler paths.
    result = []
    for case in raw["cases"]:
        s = case["summary"]
        if s["iterations"] != reps or not s["fp64_parity"]:
            raise ValueError("Invalid v4 baseline case")
        rows = case["parties"]["client"]
        if len(rows) != reps + 2 or [r["iteration"] for r in rows[1:]] != list(range(reps + 1)):
            raise ValueError("Unexpected timing records")
        measured = rows[2:]
        result.append(
            dict(
                classes=s["classes"],
                n=s["n"],
                mode=s["mode"],
                reps=reps,
                fp64_parity=s["fp64_parity"],
                eval_key_bytes=s["client_setup_eval_key_bytes"],
                peak_rss_bytes=s["peak_rss_sampled_bytes"],
                latency_ms=describe([r["ms"] for r in measured]),
                upload_bytes=describe([r["sent"] for r in measured]),
                download_bytes=describe([r["received"] for r in measured]),
                bytes_per_second=describe(
                    [1000 * (r["sent"] + r["received"]) / r["ms"] for r in measured]
                ),
            )
        )
    expected = {(k, n, m) for k in (2, 7, 9) for n in (1024, 4096) for m in ("online", "quantile")}
    if len(result) != 12 or {(r["classes"], r["n"], r["mode"]) for r in result} != expected:
        raise ValueError("Incomplete protocol baseline")
    return result
