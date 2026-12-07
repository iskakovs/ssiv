"""Distribution functions needed without SciPy."""

from __future__ import annotations

import math
from statistics import NormalDist

_ND = NormalDist()


def norm_sf2(t: float) -> float:
    """Two-sided normal p-value."""
    return 2 * _ND.cdf(-abs(t))


def norm_crit(alpha: float) -> float:
    return _ND.inv_cdf(1 - alpha / 2)


def _gamma_q(a: float, x: float) -> float:
    """Regularised upper incomplete gamma function Q(a, x)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:  # series for P(a, x)
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(10_000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    # continued fraction for Q(a, x) (modified Lentz)
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: float) -> float:
    """Survival function of the chi-squared distribution."""
    if not math.isfinite(x):
        return 0.0 if x > 0 else 1.0
    return _gamma_q(df / 2.0, x / 2.0)
