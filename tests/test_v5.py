import json
import tarfile
import numpy as np
import pytest

from src import v5, v5_eval as ev, v5_native as he, v5_bench as bench
from src.confhe.v4 import sign_v4
from src.confhe.v3 import pairwise_differences


def test_no_implicit_training_or_cache_creation(tmp_path):
    with pytest.raises(FileNotFoundError, match="No training"):
        ev.caches(tmp_path)
    assert not list(tmp_path.iterdir())


def test_original_half_and_disjoint_folds():
    splits = list(ev.partitions(101))
    assert len(splits) == 25
    assert np.array_equal(splits[0][2], np.random.default_rng(0).permutation(101)[:50])
    for _, _, a, b in splits:
        assert not np.intersect1d(a, b).size and len(a) + len(b) == 101
    assert sorted(np.concatenate([s[3] for s in splits[20:]])) == list(range(101))


def test_beta_binomial_equal_rank_uniform_case():
    # With a single calibration observation the test rank is uniform over 21 positions.
    t = ev.tolerance(1, 20, 0.5)
    assert t["expected_coverage"] == 0.5 and t["lower_hits"] == 1
    assert t["probability_below_target"] == pytest.approx(10 / 21)
    assert ev.tolerance(4, 10, 0.05)["lower_hits"] == 10


@pytest.mark.parametrize("alpha,n", [(0.1, 19), (0.05, 39)])
def test_mondrian_minimum_and_fallback(alpha, n):
    y = np.repeat([0, 1], [n - 1, n])
    parts, mapping = ev.groups(np.arange(len(y)), y, 3, alpha)
    assert mapping.tolist() == [0, 1, 0]
    assert ev.safe_rank(n - 1, alpha) > n - 1 and ev.safe_rank(n, alpha) <= n
    assert np.array_equal(parts[1], np.arange(n - 1, len(y)))


def test_nonempty_ablation_adds_only_top1_and_preserves_input():
    a = np.array([[0, 0], [1, 1], [0, 1]], bool)
    y = np.array([0, 1, 0])
    top = np.array([0, 0, 1])
    before = ev.rates([ev.metrics(a, y, top)], 0.1)
    after = ev.rates([ev.metrics(a, y, top, True)], 0.1)
    assert not a[0].any()
    assert before["empty_set_rate"] == pytest.approx(1 / 3)
    assert before["non_empty_selective_accuracy"] == 0.5
    assert after["coverage"] == pytest.approx(2 / 3)
    assert after["empty_set_rate"] == 0 and after["multi_label_rate"] == pytest.approx(1 / 3)
    assert after["per_class_coverage"] == [0.5, 1.0]
    assert after["UnderCovGap"] == pytest.approx(0.4)


def test_real_layout_controller_and_disagreement():
    x = np.linspace(-0.8, 0.8, 50)
    target = ev.safe_rank(len(x), 0.1)
    lo, h = -1.0, 1.0
    counts = []
    for i in range(12):
        mid = (lo + h) / 2
        count = np.sum((1 + sign_v4((mid - x) / (1 + abs(mid)))) / 2)
        counts.append(count)
        if count >= target:
            h = mid
        else:
            lo = mid
    raw = dict(scores=x.tolist(), values=counts, hi=[h])
    a, _, _ = he.calibration_audit([(x, 0.1)], raw)
    assert a["quantile_mismatches"] == 0 and a["count_error"]["max"] == 0
    raw["hi"] = [h + 0.1]
    with pytest.raises(RuntimeError, match="path"):
        he.calibration_audit([(x, 0.1)], raw)
    assert not he.error_stats([0.0001])["strictly_below"]["0.0001"]


@pytest.mark.parametrize("c", [2, 7, 9])
def test_batch_alignment_and_boundary_mismatch(c):
    z = np.zeros((3, c))
    q = np.zeros(c)

    def simulated(job, workers=0):
        mode, body = job
        assert mode == "O"
        f = np.fromstring(body, sep=" ")
        rows = f[c + 2 :].reshape(int(f[1]), c)
        diff = pairwise_differences(rows, 1.0)
        out = ev.products(diff, q)
        out[0, 0] = float(out[0, 0] < 0.5)
        return dict(values=out.ravel().tolist(), scores=diff.ravel().tolist())

    r = he.compare_batches(z, 1, q, q, simulated, batch_limit=2)
    assert r["set_mismatches"] == r["mismatches"] == 2
    assert r["bits"] == 3 * c
    if c == 2:
        assert r["boundary_audit"]["0.0001"]["mismatches"] == 2
    assert he.capacity(c) * c * (1 << (c - 2).bit_length()) <= 16384


def test_simd_calibration_pack_covers_every_group_once():
    parts = [(np.zeros(n), 0.1) for n in [3590, 3590] + [1000] * 18]
    packs = list(he.packs(parts))
    assert sorted(sum(packs, [])) == list(range(20))
    for ids in packs:
        mode, body = he.calibration([parts[i] for i in ids])
        c, w = map(int, body.split()[:2])
        assert mode == "C" and c * w <= 32768


def test_warmup_excluded_and_bytes_amortized():
    times = iter([10000, 100, 200, 300])

    def run(job, workers):
        t = next(times)
        return dict(
            values=[0.8],
            workers=workers,
            latency_ms=[t] * workers,
            he_ms=[t / 2] * workers,
            wall_ms=t,
            upload=100,
            download=20,
            peak_rss_bytes=1,
        )

    r = bench.benchmark(run, ("O", ""), 5, 2, 3)
    assert r["wave_ms"]["median"] == 200 and r["wave_ms"]["iqr"] == 100
    assert r["upload_per_query"] == 20 and r["download_per_query"] == 4
    assert r["amortized_ms"]["median"] == 20
    assert bench.thread_counts(list(range(6))) == [1, 4, 6]


def test_fixture_is_deterministic():
    assert v5.fixture()["passed"]
    assert v5.fixture() == v5.fixture()


def test_export_whitelist_excludes_private_files(tmp_path):
    (tmp_path / "private.log").write_text("no")
    (tmp_path / "checkpoint.pt").write_bytes(b"no")
    d = dict(dataset="pathmnist", model="densenet121", summary=[])
    a = dict(
        scope=[],
        gates={"real_encrypted_sets": False},
        encrypted=[],
        evaluations=[d],
        scaling=[],
        protocol=[],
        binary_fixture=v5.fixture(),
    )
    archive = tmp_path / "result.tar.gz"
    v5.publish(tmp_path, a, [d], archive)
    with tarfile.open(archive) as f:
        assert f.getnames() == ["v5_audit.json", "v5_summary.md", "v5/pathmnist_densenet121.json"]
        assert json.load(f.extractfile("v5_audit.json")) == a
        assert all(not e.uname for e in f)


def test_incomplete_protocol_is_not_a_pass():
    with pytest.raises(ValueError, match="Incomplete"):
        bench.protocol_table(dict(cases=[]), 10)


def test_native_pipeline_uses_encrypted_brackets_for_thresholds():
    # Exercise the file-free wire format on a known plaintext oracle. Deliberately
    # reverse one whole search path to check that threshold drift is detected.
    rng = np.random.default_rng(17)
    z = rng.uniform(-0.4, 0.4, (320, 2))
    y = z.argmax(axis=1)
    cache = ev.Cache("synthetic", "unit", z, y, 1.0, 1.0, 1.0, [])
    calls = []

    def oracle(job, workers=0):
        mode, body = job
        f = iter(np.fromstring(body, sep=" "))
        c = int(next(f))
        if mode == "C":
            next(f)
            raw, values, his = [], [], []
            for g in range(c):
                n, rank = int(next(f)), next(f)
                x = np.array([next(f) for _ in range(n)])
                raw.extend(x)
                a, b = -1.0, 1.0
                counts = []
                for _ in range(12):
                    mid = (a + b) / 2
                    count = (
                        0.0 if g == 0 else float(np.sum((1 + sign_v4((mid - x) / (1 + abs(mid)))) / 2))
                    )
                    counts.append(count)
                    if count >= rank:
                        b = mid
                    else:
                        a = mid
                values.append(counts)
                his.append(b)
            return dict(scores=raw, hi=his, values=np.array(values).T.ravel())
        n = int(next(f))
        q = np.array([next(f) for _ in range(c)])
        calls.append(q)
        x = np.array(list(f)).reshape(n, c)
        dif = pairwise_differences(x, 1.0)
        return dict(scores=dif.ravel(), values=ev.products(dif, q).ravel())

    r = he.real_parity(cache, 0, oracle)
    assert not r["quantile_pass"] and not r["count_pass"] and not r["parity_pass"]
    assert np.all(calls[0] == 2.0) and np.all(calls[1] != 2.0)
    assert len(r["online"]) == 8 and r["product_pass"]


def test_protocol_whitelist_and_timing():
    cases = []
    for n in (1024, 4096):
        for c in (2, 7, 9):
            for mode in ("online", "quantile"):
                s = dict(
                    iterations=2,
                    fp64_parity=True,
                    n=n,
                    classes=c,
                    mode=mode,
                    client_setup_eval_key_bytes=45,
                    peak_rss_sampled_bytes=100,
                )
                records = [{}] + [
                    dict(iteration=i, sent=50, received=80, ms=t) for i, t in enumerate([999, 10, 20])
                ]
                cases.append(dict(summary=s, parties=dict(client=records)))
    table = bench.protocol_table(dict(cases=cases, build={"local": "private"}), 2)
    assert "private" not in json.dumps(table)
    assert len(table) == 12 and table[0]["latency_ms"]["median"] == 15
