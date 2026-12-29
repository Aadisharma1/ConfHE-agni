"""Cached-only, deterministic comparisons with the frozen v4 experiment."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import numpy as np
from scipy.stats import betabinom
from .experiment import CLASSES, COUNTS, REFERENCE
from .confhe.conformal_eval import softmax_lac, margin_df, conformal_quantile
from .confhe.v3 import pairwise_differences
from .confhe.v4 import certificate, conservative_quantile_v4, online_threshold, sign_online_v4, EPS_COUNT

ALPHAS = (0.10, 0.05)
BUDGETS = (0.0001, 0.001)
MARGINAL = "signed_pairwise_df"
MONDRIAN = "signed_pairwise_mondrian"
GUARDED = "mondrian_include_rare"


@dataclass
class Cache:
    name: str
    model: str
    z: np.ndarray
    labels: np.ndarray
    scale: float
    temperature: float
    clip: float
    baseline: list

    @property
    def tag(self):
        return self.name + "_" + self.model


def caches(root, reference=REFERENCE):
    result = []
    for model in ("densenet121", "resnet18"):
        for name in ("pathmnist", "pneumoniamnist", "dermamnist"):
            dense = model == "densenet121"
            cache = root / name / "logits.npz" if dense else reference / (name + ".npz")
            meta = root / name / "evaluation.json" if dense else reference / "confhe_v4_summary.json"
            for path in (cache, meta):
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing {name} {model} cache: {path}. Restore it. No training."
                    )
            d = json.loads(meta.read_text(encoding="utf8"))
            if not dense:
                d = d["datasets"][name]
            t, m = float(d["T_cal"]), float(d["M_pair"])
            with np.load(cache, allow_pickle=False) as f:
                z, v = f["logits"].astype(float), f["val_logits"].astype(float)
                y = f["labels"].reshape(-1)
                if dense and (
                    d["config"]["smoke"]
                    or d["config"]["model"] != model
                    or json.loads(str(f["config"])) != d["config"]
                    or int(f["selected_epoch"]) != d["selected_epoch"]
                ):
                    raise ValueError("Inconsistent DenseNet artifacts for " + name)
            _, nv, nt = COUNTS[name]
            k = CLASSES[name]
            if (
                d["dataset"] != name
                or z.shape != (nt, k)
                or v.shape != (nv, k)
                or y.shape != (nt,)
                or not np.array_equal(np.unique(y), np.arange(k))
                or not all(np.isfinite(a).all() for a in (z, v, t, m))
                or min(t, m) <= 0
            ):
                raise ValueError("Invalid cache for " + name)
            z, v = z / t, v / t
            if np.ptp(z, axis=1).max() > m:
                raise ValueError("Out-of-domain logits for " + name)
            clip = max(float(np.quantile(v.max(axis=1, keepdims=True) - v, 0.9)), 1e-6)
            result.append(Cache(name, model, z, y.astype(int), m, t, clip, d["summary"]))
    return result


def partitions(n, folds=5):
    # Same half splits as run_v4. K-fold test sets are disjoint; calibration sets overlap.
    if not 2 <= folds <= n:
        raise ValueError("Invalid fold count")
    rng = np.random.default_rng(0)
    for i in range(20):
        p = rng.permutation(n)
        yield "v4", i, p[: n // 2], p[n // 2 :]
    blocks = np.array_split(np.random.default_rng(0).permutation(n), folds)
    for i, test in enumerate(blocks):
        yield "disjoint", i, np.concatenate(blocks[:i] + blocks[i + 1 :]), test


@lru_cache(None)
def tolerance(n, m, alpha):
    """Exact rank benchmark for continuous i.i.d. scores; not a model of CKKS noise."""
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return dict(rank=k, lower_hits=m, expected_coverage=1.0, probability_below_target=0.0)
    law = betabinom(m, k, n + 1 - k)
    return dict(
        rank=k,
        lower_hits=int(law.ppf(0.05)),
        expected_coverage=k / (n + 1),
        probability_below_target=float(law.cdf(math.ceil(m * (1 - alpha)) - 1)),
    )


def groups(scores, labels, classes, alpha):
    # k + positive guard must fit in n. Keep the marginal rule for rarer strata.
    minimum = math.ceil(2 / alpha) - 1
    parts = [scores]
    mapping = []
    for c in range(classes):
        subset = scores[labels == c]
        if len(subset) < minimum:
            mapping.append(0)
        else:
            mapping.append(len(parts))
            parts.append(subset)
    return parts, np.asarray(mapping)


def safe_rank(n, alpha):
    return math.ceil((n + 1) * (1 - alpha)) + n * certificate()["delta_bs"] + EPS_COUNT


def thresholds(highs, k, eps):
    # Sentinel 2 represents public saturation. Never feed the sentinel to a polynomial.
    return np.array(
        [
            2.0 if h is None or (t := online_threshold(h, k, eps))["include_all"] else t["q_online"]
            for h in highs
        ]
    )


def products(differences, q):
    t = np.where(q == 2, 0.0, q)[None, :, None]
    x = (t - differences) / (1 + abs(t))
    if np.max(np.abs(x)) > 1:
        raise ValueError("Invalid sign argument")
    r = np.prod((1 + sign_online_v4(x)) / 2, axis=2)
    r[:, q == 2] = 1.0
    return r


def metrics(inc, y, top, force=False):
    if force:
        inc = inc.copy()
        empty = ~inc.any(axis=1)
        inc[empty, top[empty]] = True
    hits = inc[np.arange(len(y)), y]
    sizes = inc.sum(axis=1)
    one, some = sizes == 1, sizes > 0
    return dict(
        hits=int(hits.sum()),
        size_sum=int(sizes.sum()),
        empty=int((~some).sum()),
        multi=int((sizes > 1).sum()),
        singleton_hits=int(hits[one].sum()),
        top1_nonempty_hits=int(((top == y) & some).sum()),
        class_hits=np.bincount(y[hits], minlength=inc.shape[1]).tolist(),
        class_total=np.bincount(y, minlength=inc.shape[1]).tolist(),
    )


def rates(rows, alpha):
    def count(k):
        return sum(r[k] for r in rows)

    hits, n = (np.array([r[k] for r in rows]).sum(axis=0) for k in ("class_hits", "class_total"))
    total = int(n.sum())
    cls = [float(h / t) if t else None for h, t in zip(hits, n)]
    observed = np.asarray([x for x in cls if x is not None])
    nonempty = total - count("empty")
    single = nonempty - count("multi")
    return dict(
        coverage=count("hits") / total,
        mean_set_size=count("size_sum") / total,
        per_class_coverage=cls,
        class_counts=n.tolist(),
        worst_class_coverage=float(observed.min()),
        UnderCovGap=max(0.0, float(1 - alpha - observed.min())),
        CovGap=float(np.abs(observed - (1 - alpha)).mean()),
        empty_set_rate=count("empty") / total,
        multi_label_rate=count("multi") / total,
        non_empty_selective_accuracy=count("hits") / nonempty if nonempty else None,
        top1_accuracy_nonempty=count("top1_nonempty_hits") / nonempty if nonempty else None,
        singleton_accuracy=count("singleton_hits") / single if single else None,
    )


def evaluate(cache, folds=5):
    z, y = cache.z, cache.labels
    c = z.shape[1]
    diff = pairwise_differences(z, cache.scale)
    scores = diff.max(axis=2)[np.arange(len(y)), y]
    exact = {"softmax_lac": softmax_lac(z), "margin_df_legacy": margin_df(z, cache.clip, clip=True)}
    grouped, splits, theory = {}, [], {}
    for protocol, i, cal, test in partitions(len(y), folds):
        top = z[test].argmax(axis=1)
        for alpha in ALPHAS:
            law = tolerance(len(cal), len(test), alpha)
            tag = f"{len(cal)}_{len(test)}_{alpha}"
            theory[tag] = dict(n_cal=len(cal), n_test=len(test), alpha=alpha, **law)
            parts, mapping = groups(scores[cal], y[cal], c, alpha)
            hi = [conservative_quantile_v4(p, alpha)["q_hi"] for p in parts]
            masks = {
                key: a[test] <= conformal_quantile(a[cal, y[cal]], alpha) for key, a in exact.items()
            }
            denom = float(masks["softmax_lac"].sum()) / len(test)
            for eps in BUDGETS:
                q = thresholds(hi, c, eps)
                masks[MARGINAL] = products(diff[test], np.repeat(q[0], c)) >= 0.5
                masks[MONDRIAN] = products(diff[test], q[mapping]) >= 0.5
                # Public postprocessing ablation. Never use a test label to select a fallback.
                masks[GUARDED] = masks[MONDRIAN] | (mapping == 0)[None, :]
                for method, inc in masks.items():
                    for forced in [False, True] if method in (MARGINAL, MONDRIAN) else [False]:
                        r = metrics(inc, y[test], top, forced)
                        r["inflation_pct"] = (
                            100 * (r["size_sum"] / len(test) / denom - 1) if denom else None
                        )
                        r["miss"] = r["hits"] / len(test) < 1 - alpha
                        r["below_tolerance"] = r["hits"] < law["lower_hits"]
                        r["fallback"] = (
                            np.flatnonzero(mapping == 0).tolist()
                            if method in (MONDRIAN, GUARDED)
                            else []
                        )
                        key = (protocol, method, alpha, eps, forced)
                        grouped.setdefault(key, []).append(r)
                        splits.append(
                            dict(
                                protocol=protocol,
                                split=i,
                                method=method,
                                alpha=alpha,
                                eps_s=eps,
                                non_empty_fallback=forced,
                                reference=tag,
                                inflation_pct=r["inflation_pct"],
                                fallback_classes=r["fallback"],
                                below_tolerance=r["below_tolerance"],
                                **rates([r], alpha),
                            )
                        )
    summary = []
    for (protocol, method, alpha, eps, forced), rs in grouped.items():
        row = rates(rs, alpha)
        inflation = float(np.mean([r["inflation_pct"] for r in rs]))
        row.update(
            protocol=protocol,
            method=method,
            alpha=alpha,
            eps_s=eps,
            non_empty_fallback=forced,
            inflation_pct=inflation,
            splits=len(rs),
            below_target=sum(r["miss"] for r in rs),
            expected_misses_reference=sum(
                tolerance(len(y) - sum(r["class_total"]), sum(r["class_total"]), alpha)[
                    "probability_below_target"
                ]
                for r in rs
            ),
            below_tolerance=sum(r["below_tolerance"] for r in rs),
            fallback_classes=sorted(set().union(*(r["fallback"] for r in rs))),
            primary_pass=row["coverage"] >= 1 - alpha and inflation <= 10,
            class_target_pass=row["worst_class_coverage"] >= 1 - alpha,
        )
        if protocol == "v4" and not forced and method not in (MONDRIAN, GUARDED):
            base = next(
                b
                for b in cache.baseline
                if (b["method"], b["alpha"], b["eps_s"]) == (method, alpha, eps)
            )
            if any(
                abs(row[f] - base[f]) > 1e-11 for f in ("coverage", "mean_set_size", "inflation_pct")
            ):
                raise RuntimeError(f"Frozen v4 mismatch: {cache.tag} {method} {alpha} {eps}")
        summary.append(row)
    return dict(
        dataset=cache.name,
        model=cache.model,
        T_cal=cache.temperature,
        M_pair=cache.scale,
        summary=summary,
        splits=splits,
        beta_binomial=theory,
    )
