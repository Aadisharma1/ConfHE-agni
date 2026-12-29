"""Trusted-owner audit of encrypted counts and products. Raw probes stay in memory."""

from contextlib import contextmanager
import json
import os
import subprocess
import numpy as np
from .confhe.conformal_eval import conformal_quantile
from .confhe.v3 import pairwise_differences
from .confhe.v4 import conservative_quantile_v4, sign_v4, EPS_COUNT, EPS_ONLINE
from .v5_eval import (
    groups,
    thresholds,
    safe_rank,
    partitions,
    products,
    ALPHAS,
    BUDGETS,
    MARGINAL,
    MONDRIAN,
)


def floats(a):
    return " ".join(map(repr, np.asarray(a).ravel().tolist()))


def calibration(parts):
    width = 1 << (max(len(p) for p, alpha in parts) - 1).bit_length()
    if len(parts) * width > 32768 or width > 4096:
        raise ValueError("Too many calibration lanes")
    fields = [str(len(parts)), str(width)]
    for p, alpha in parts:
        fields.extend((str(len(p)), str(safe_rank(len(p), alpha)), floats(p)))
    return "C", " ".join(fields)


def capacity(c):
    return 16384 // (c * (1 << (c - 2).bit_length()))


def online(z, scale, q):
    n, c = z.shape
    if not 0 < n <= capacity(c) or len(q) != c:
        raise ValueError("Invalid online batch")
    return "O", f"{c} {n} {floats(q)} {floats(z / scale)}"


@contextmanager
def engine(binary, cpus=None):
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(len(cpus) if cpus else 1),
        OMP_DYNAMIC="FALSE",
        OMP_MAX_ACTIVE_LEVELS="1",
        OMP_PROC_BIND="true",
        OMP_PLACES="cores",
    )
    cmd = [str(binary)]
    if cpus:
        cmd = ["taskset", "-c", ",".join(map(str, cpus)), *cmd]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
    ) as proc:

        def read():
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"OpenFHE stopped with status {proc.wait()}")
            return json.loads(line)

        def run(job, workers=0):
            mode, data = job
            proc.stdin.write(f"{mode} {workers} {data}\n")
            proc.stdin.flush()
            return read()

        try:
            yield read(), run
        except BaseException:
            proc.terminate()
            raise
        else:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("Native audit failed")


def error_stats(errors):
    x = np.abs(np.asarray(errors, dtype=float)).ravel()
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Missing or nonfinite error probe")
    return dict(
        n=len(x),
        median=float(np.median(x)),
        p99=float(np.quantile(x, 0.99)),
        p99_9=float(np.quantile(x, 0.999)),
        max=float(x.max()),
        strictly_below={str(e): bool(x.max() < e) for e in BUDGETS},
    )


def calibration_audit(parts, result):
    hi = np.asarray(result["hi"])
    counts = np.asarray(result["values"]).reshape(12, len(parts))
    scores = np.concatenate([x for x, a in parts])
    if np.shape(result["scores"]) != scores.shape or hi.shape != (len(parts),):
        raise ValueError("Missing CKKS calibration output")
    errors, margins, refs = [], [], []
    for i, (x, alpha) in enumerate(parts):
        target = safe_rank(len(x), alpha)
        refs.append(conservative_quantile_v4(x, alpha)["q_hi"])
        lo, h = -1.0, 1.0
        for observed in counts[:, i]:
            mid = (lo + h) / 2
            want = float(np.sum((1 + sign_v4((mid - x) / (1 + abs(mid)))) / 2))
            errors.append(observed - want)
            margins.append(abs(want - target))
            if observed >= target:
                h = mid
            else:
                lo = mid
        if h != hi[i]:
            raise RuntimeError("Inconsistent native bisection path")
    exact = [conformal_quantile(x, a) for x, a in parts]
    return (
        dict(
            bracket_vs_exact_order_statistic=error_stats(hi - exact),
            score_error=error_stats(result["scores"] - scores),
            count_error=error_stats(errors),
            min_count_margin=min(margins),
            quantile_error=error_stats(hi - refs),
            quantile_mismatches=int(np.count_nonzero(hi != refs)),
        ),
        hi,
        np.array(refs),
    )


def compare_batches(z, scale, actual_q, reference_q, run, batch_limit=None):
    size = capacity(z.shape[1])
    if batch_limit:
        size = min(size, batch_limit)
    scores, local, total, boundary, changed = [], [], [], [], []
    set_misses = 0
    for off in range(0, len(z), size):
        chunk = z[off : off + size]
        r = run(online(chunk, scale, actual_q))
        diff = pairwise_differences(chunk, scale)
        scores.extend(np.asarray(r["scores"]).reshape(diff.shape).ravel() - diff.ravel())
        actual = np.asarray(r["values"]).reshape(chunk.shape)
        fp = products(diff, reference_q)
        same_q = products(diff, actual_q)
        local.extend((actual - same_q).ravel())
        total.extend((actual - fp).ravel())
        boundary.extend(np.abs(fp - 0.5).ravel())
        mismatch = (actual >= 0.5) != (fp >= 0.5)
        changed.extend(mismatch.ravel())
        set_misses += int(mismatch.any(axis=1).sum())
    boundary, changed = np.asarray(boundary), np.asarray(changed)
    return dict(
        pair_error=error_stats(scores),
        product_error_same_threshold=error_stats(local),
        end_to_end_product_error=error_stats(total),
        patients=len(z),
        bits=len(changed),
        mismatches=int(changed.sum()),
        match_rate=1 - float(changed.mean()),
        set_mismatches=set_misses,
        set_match_rate=1 - set_misses / len(z),
        nearest_fp64_margin=float(boundary.min()),
        nearest_decision_error=float(abs(total[boundary.argmin()])),
        boundary_audit={
            str(t): dict(bits=int((boundary <= t).sum()), mismatches=int(changed[boundary <= t].sum()))
            for t in BUDGETS
        },
    )


def plans(cache, split):
    _, _, cal, test = next(p for p in partitions(len(cache.z)) if p[:2] == ("v4", split))
    z, y = cache.z[cal], cache.labels[cal]
    scores = pairwise_differences(z, cache.scale).max(2)[np.arange(len(y)), y]
    parts, maps = [], {}
    for alpha in ALPHAS:
        arrays, mapping = groups(scores, y, z.shape[1], alpha)
        maps[alpha] = (len(parts), mapping)
        parts.extend((x, alpha) for x in arrays)
    return parts, maps, cache.z[test]


def packs(parts):
    # Independent bisection controllers share a ciphertext, including both alpha values.
    order = sorted(range(len(parts)), key=lambda i: len(parts[i][0]), reverse=True)
    while order:
        w = 1 << (len(parts[order[0]][0]) - 1).bit_length()
        n = min(32, 32768 // w)
        yield order[:n]
        order = order[n:]


def real_parity(cache, split, run, *, diagnostic_limit=None):
    parts, maps, z = plans(cache, split)
    k = z.shape[1]
    real, ref = np.empty(len(parts)), np.empty(len(parts))
    calibration_rows, online_rows = [], []
    for indices in packs(parts):
        selected = [parts[i] for i in indices]
        row, real[indices], ref[indices] = calibration_audit(selected, run(calibration(selected)))
        calibration_rows.append(dict(indices=indices, **row))
    for alpha, (start, mapping) in maps.items():
        for eps in BUDGETS:
            qr, qf = thresholds(real, k, eps), thresholds(ref, k, eps)
            for method, indices in [(MARGINAL, np.zeros(k, dtype=int)), (MONDRIAN, mapping)]:
                patients = z if diagnostic_limit is None else z[:diagnostic_limit]
                row = compare_batches(
                    patients, cache.scale, qr[start + indices], qf[start + indices], run
                )
                online_rows.append(dict(alpha=alpha, eps_s=eps, method=method, **row))
    # Combine worst observed calibration and inference errors in normalized score units.
    # Quantile disagreement and product/count errors have independent gates.
    bound = max(x["score_error"]["max"] for x in calibration_rows) + max(
        x["pair_error"]["max"] for x in online_rows
    )
    return dict(
        dataset=cache.name,
        model=cache.model,
        split=split,
        n_cal=len(parts[0][0]),
        n_test=len(z),
        calibration_layout={
            str(a): dict(
                marginal_index=s,
                class_indices=(s + m).tolist(),
                fallback_classes=np.flatnonzero(m == 0).tolist(),
            )
            for a, (s, m) in maps.items()
        },
        complete=diagnostic_limit is None,
        calibration=calibration_rows,
        online=online_rows,
        eps_s_hat=float(np.nextafter(bound, np.inf)),
        score_budget={str(e): bound < e for e in BUDGETS},
        count_pass=all(x["count_error"]["max"] < EPS_COUNT for x in calibration_rows),
        product_pass=all(x["product_error_same_threshold"]["max"] < EPS_ONLINE for x in online_rows),
        quantile_pass=all(x["quantile_mismatches"] == 0 for x in calibration_rows),
        parity_pass=all(x["mismatches"] == 0 for x in online_rows),
    )
