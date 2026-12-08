"""Synthetic shift-share data for examples, tutorials and tests."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd


class Example(NamedTuple):
    data: pd.DataFrame
    shares: pd.DataFrame
    shocks: pd.Series
    sectors: pd.DataFrame


def simulate(
    n_regions: int = 300,
    n_periods: int = 2,
    n_sectors: int = 50,
    *,
    beta: float = -0.5,
    complete: bool = False,
    seed: int | None = 0,
) -> Example:
    """A region x period panel with a shift-share instrument and a known effect.

    The layout follows applications such as Autor, Dorn and Hanson (2013): one
    row per region and period, and one share column per sector and period
    (``"s07_p1"``: sector 7 in period 1), so that each column is one shock. The
    treatment ``x`` responds to the instrument ``z = shares @ shocks``; the
    outcome is ``y = beta * x + region effect + period effect + error``, with
    an error correlated with ``x``, so OLS is biased and IV is not. Shocks
    have a different mean in each period, and shares sum to less than one
    (unless ``complete``), so the incomplete-shares control by period
    matters.

    Returns
    -------
    Example
        Named tuple ``(data, shares, shocks, sectors)``. ``data`` has
        ``region``, ``period``, ``state`` (a cluster of regions), ``y``, ``x``,
        ``z``, a control ``c`` and a pre-period outcome ``y_lag``. ``shares``
        has the regions x (sector, period) shares, indexed like ``data``.
        ``shocks`` has one shock per share column. ``sectors`` has, per share
        column, the ``sector``, ``period``, a sector ``group`` (e.g. 2-digit
        industry) and a pre-period characteristic ``pre_growth``.
    """
    rng = np.random.default_rng(seed)
    n_r, n_t, n_k = n_regions, n_periods, n_sectors
    raw = rng.gamma(0.35, size=(n_r, n_k))
    base = raw / raw.sum(axis=1, keepdims=True)
    if not complete:
        base *= rng.uniform(0.2, 0.6, size=(n_r, 1))  # e.g. manufacturing share
    group = np.arange(n_k) // 5
    names = [f"s{k:02d}" for k in range(n_k)]
    cols, sector_rows = [], []
    g_all = []
    for t in range(n_t):
        g_t = rng.normal(0.5 * t, 1.0, size=n_k) + rng.normal(0, 0.5, size=n_k // 5 + 1)[group]
        for k in range(n_k):
            cols.append(f"{names[k]}_p{t + 1}")
            sector_rows.append((names[k], t + 1, int(group[k])))
        g_all.append(g_t)
    shocks = pd.Series(np.concatenate(g_all), index=cols, name="shock")
    region = np.repeat(np.arange(n_r), n_t)
    period = np.tile(np.arange(1, n_t + 1), n_r)
    shares = np.zeros((n_r * n_t, n_k * n_t))
    for t in range(n_t):
        rows = period == t + 1
        drifted = base * rng.uniform(0.9, 1.1, size=(n_r, n_k))
        drifted *= base.sum(axis=1, keepdims=True) / drifted.sum(axis=1, keepdims=True)
        shares[rows, t * n_k : (t + 1) * n_k] = drifted
    z = shares @ shocks.to_numpy()
    reg_fe = rng.normal(size=n_r)[region]
    per_fe = 0.3 * (period - 1)
    c = rng.normal(size=n_r * n_t)
    u = rng.normal(size=n_r * n_t)
    x = 2.5 * z + 0.4 * c + 0.5 * reg_fe + 0.6 * u + rng.normal(scale=0.5, size=n_r * n_t)
    y = beta * x + 0.3 * c + reg_fe + per_fe + u + rng.normal(scale=0.5, size=n_r * n_t)
    data = pd.DataFrame(
        {
            "region": region,
            "period": period,
            "state": region // 10,
            "y": y,
            "x": x,
            "z": z,
            "c": c,
            "y_lag": reg_fe + rng.normal(size=n_r * n_t),
        }
    )
    sectors = pd.DataFrame(sector_rows, columns=["sector", "period", "group"], index=cols)
    sectors["pre_growth"] = rng.normal(size=len(cols))
    shares_df = pd.DataFrame(shares, index=data.index, columns=cols)
    return Example(data, shares_df, shocks, sectors)
