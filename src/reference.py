"""Public test oracles. No private shares or CKKS plaintexts enter these functions."""
import math
import numpy as np
from .confhe.v4 import sign_v4, pairwise_indicator_v4, online_threshold
from .confhe.quantile_sim import rotate_add_sum

Q0 = 1152921504606584833


def nonnegative(a, b, q=Q0):
    """Mirror Session::nonnegative. Python integers are already zero-extended."""
    if not ((1 << 59) <= q < (1 << 60) and q & 1 and 0 <= a < q and 0 <= b < q):
        raise ValueError('invalid 60-bit inputs')
    total = a + b
    assert total < (1 << 61)
    residue = total - q if total >= q else total
    return q // 2 >= residue


def search(n, *, margins=None):
    x = 1.8 * ((np.arange(n) * 37) % 1009) / 1008.0 - .9
    target = math.ceil((n + 1) * .9) + n * 5e-7 + .05
    lo, hi = -1., 1.
    bits = ''
    for _ in range(12):
        mid = (lo + hi) / 2
        values = (1 + sign_v4((mid - x) / (1 + abs(mid)))) / 2
        count, _ = rotate_add_sum(values)
        if margins is not None:
            margins.append(count - target)
        if count >= target:
            hi = mid
            bits += '1'
        else:
            lo = mid
            bits += '0'
    return bits, hi


def membership(hi, classes, *, warmup=False):
    threshold = online_threshold(hi, classes)
    if threshold['include_all']:
        return '1' * classes
    z = np.array([[(y*17 % 101 - 50) / 100. for y in range(classes)]])
    if classes == 2 and warmup:
        z = np.array([[-.45, .45]])
    values = pairwise_indicator_v4(z, 1., threshold['q_online'])[0]
    return ''.join('1' if v >= .5 else '0' for v in values)
