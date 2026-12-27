import math
import random
import numpy as np
import pytest
import z3
from src.reference import Q0, nonnegative, search, membership
from src.confhe.v4 import A1, conservative_quantile_v4, online_threshold


def test_all_60bit_share_pairs():
    # Prove the signed comparison and the absence of signed overflow under the input contract.
    a, b = z3.Ints('a b')
    total = a + b
    reduced = z3.If(total >= Q0, total - Q0, total)
    exact = total % Q0
    signed = z3.If(exact > Q0//2, exact - Q0, exact)
    s = z3.Solver()
    s.add(a >= 0, a < Q0, b >= 0, b < Q0)
    s.add(z3.Or(total >= 2**61, total - Q0 < -(2**61), reduced != exact,
                (reduced <= Q0//2) != (signed >= 0)))
    assert s.check() == z3.unsat


def test_fixed_width_emp_equivalence():
    a, b = z3.BitVecs('a b', 60)
    total = z3.ZeroExt(2, a) + z3.ZeroExt(2, b)
    reduced = z3.If(total >= Q0, total - Q0, total)
    # Independent sign oracle uses the two possible intervals for the unreduced sum.
    expected = z3.Or(z3.ULE(total, Q0//2),
                     z3.And(z3.UGE(total, Q0), z3.ULE(total, Q0 + Q0//2)))
    s = z3.Solver()
    s.add(z3.ULT(a, Q0), z3.ULT(b, Q0), (reduced <= Q0//2) != expected)
    assert s.check() == z3.unsat


@pytest.mark.parametrize('r', [0, 1, Q0//2, Q0//2+1, Q0-1])
def test_wraparound_and_saturation(r):
    half = Q0 // 2
    for x in [-half, -half+1, -1, 0, 1, half-1, half]:
        assert nonnegative(r, (x-r) % Q0) == (float(x) >= 0)
    for x in [0, Q0-1, Q0, -1]:
        if x not in (0, Q0-1):
            with pytest.raises(ValueError):
                nonnegative(r, x)


def test_fp64_count_and_membership_both_sides():
    rng = random.Random(843)
    for threshold in (.5, math.ceil(1025*.9) + 1024*5e-7 + .05):
        for offset in (-.05, -.0001, -2**-40, 0., 2**-40, .0001, .05):
            score = threshold + offset
            x = round((score-threshold) * 2**40)
            for _ in range(128):
                r = rng.randrange(Q0)
                assert nonnegative(r, (x-r) % Q0) == (score >= threshold)


@pytest.mark.parametrize('classes', [2, 7, 9])
def test_asymmetric_saturation(classes):
    a = A1[classes]
    for target in (-a, 1-2*a):
        hi = (target - .0035 - .001) / (1 + math.copysign(.0035, target-.0045))
        for x in (hi-1e-10, hi, hi+1e-10):
            actual = online_threshold(x, classes)
            cal = min(1., x + (1+abs(x))*.0035 + .001)
            expected = (cal+a)/(1-a if cal >= -a else 1+a)
            assert actual['include_all'] == (expected >= 1)
            assert actual['q_online'] == (None if expected >= 1 else expected)
    assert membership(1., classes) == '1' * classes
    assert conservative_quantile_v4(np.ones(4), .05)['include_all']


@pytest.mark.parametrize('n', [1024, 4096])
def test_public_fixture_vs_v4(n):
    scores = 1.8*((np.arange(n)*37) % 1009)/1008. - .9
    bits, hi = search(n)
    assert len(bits) == 12
    assert hi == conservative_quantile_v4(scores, .1)['q_hi']
    assert membership(hi, 2) == '11'
    assert membership(hi, 2, warmup=True) == '01'
    for c in (2, 7, 9):
        assert set(membership(hi, c, warmup=True)) == {'0', '1'}
        assert len(membership(hi, c)) == c


def test_divergent_bit_is_saved_and_rejected(monkeypatch, tmp_path):
    import json
    from src import serial

    # Flip the first ambiguous decision in the public fixture. No timing data is needed.
    margins = []
    expected, _ = search(1024, margins=margins)
    index = next(i for i, value in enumerate(margins) if abs(value) <= .05)
    flipped = expected[:index] + str(1 - int(expected[index])) + expected[index+1:]
    rows = [{'ring_dimension': 65536}, {'bits': flipped}, {'bits': expected}]
    monkeypatch.setattr(serial, 'pair', lambda *_: ({'server': rows, 'client': rows}, None))
    with pytest.raises(RuntimeError, match='Strict parity failed'):
        serial.measure(None, 2, 1024, 'quantile', 1, None, tmp_path)
    failure = json.loads((tmp_path / 'parity_failure_2_1024_quantile.json').read_text())
    assert failure['round'] == index + 1 and failure['within_count_budget']
    assert failure['fp64_count_minus_target'] == margins[index]
