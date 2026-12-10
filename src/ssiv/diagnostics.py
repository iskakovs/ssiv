"""Diagnostics for shift-share designs that rest on exogenous shocks.

These follow the "many exogenous shifts" checklist of Borusyak, Hull and
Jaravel (2025, *Journal of Economic Perspectives* 39(1)): describe the shocks
with their importance weights (step 5), test balance at the shock level and at
the location level (step 6), and see which locations and shocks carry the
estimate when effects are heterogeneous (Appendix A.2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import _design
from ._linalg import wls_residuals
from ._stats import norm_sf2
from .instrument import _as_frame, align_shocks
from .shocklevel import _shock_level_iv


def _importance(shares: pd.DataFrame, weights) -> np.ndarray:
    """Average exposure ``s_n = sum_l e_l s_ln / sum_l e_l``."""
    a = shares.to_numpy(float)
    e = np.ones(a.shape[0]) if weights is None else np.asarray(weights, float)
    if e.shape != (a.shape[0],):
        raise ValueError("weights must have one value per row of shares")
    ok = ~np.isnan(a).any(axis=1) & ~np.isnan(e)
    return (a[ok].T @ e[ok]) / e[ok].sum()


def _sector_matrix(shares: pd.DataFrame, values, name: str) -> pd.DataFrame:
    """Sector-level variables aligned to the share columns."""
    if isinstance(values, pd.Series):
        values = values.to_frame()
    if isinstance(values, pd.DataFrame):
        if isinstance(values.index, pd.RangeIndex) and len(values) == shares.shape[1]:
            out = values.set_axis(shares.columns, axis=0)
        else:
            missing = [c for c in shares.columns if c not in values.index]
            if missing:
                raise KeyError(f"{name}: no row for {len(missing)} sector(s), e.g. {missing[:3]}")
            out = values.loc[shares.columns]
        return out.astype(float)
    arr = np.asarray(values, float)
    arr = arr.reshape(-1, 1) if arr.ndim == 1 else arr
    if arr.shape[0] != shares.shape[1]:
        raise ValueError(f"{name} must have one row per column of shares")
    return pd.DataFrame(arr, index=shares.columns).rename(columns=lambda j: f"{name}{j}")


def _weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Percentile with analytic weights, following Stata's ``summarize, detail``."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws)
    p = q * cw[-1]
    tol = 1e-12 * cw[-1]
    i = int(np.searchsorted(cw, p + tol, side="right"))
    i = min(i, xs.size - 1)
    if i > 0 and abs(cw[i - 1] - p) <= tol:
        return float((xs[i - 1] + xs[i]) / 2)
    return float(xs[i])


def _describe(g: np.ndarray, w: np.ndarray) -> dict:
    """Weighted mean, SD (analytic weights) and quartiles."""
    w = w / w.sum()
    m = float(np.sum(w * g))
    k = g.size
    var = float(np.sum(w * (g - m) ** 2)) * (k / (k - 1) if k > 1 else np.nan)
    p25, p50, p75 = (_weighted_quantile(g, w, q) for q in (0.25, 0.5, 0.75))
    return {
        "mean": m,
        "sd": float(np.sqrt(var)),
        "p25": p25,
        "median": p50,
        "p75": p75,
        "iqr": p75 - p25,
    }


@dataclass
class ShockSummary:
    """Descriptive statistics of the shocks with their importance weights.

    ``table`` has one row per sector with average exposure ``s_n``, its
    normalised version ``weight`` (summing to one), the shock ``g`` and, with
    shock-level controls, the residualised shock ``g_resid``. ``stats`` holds
    the summary: weighted mean, SD and quartiles of the shocks, the number of
    shocks, the effective number of shocks ``1 / sum(weight**2)`` and the
    largest weight, plus the same at the level of sector clusters.
    """

    table: pd.DataFrame
    stats: pd.Series

    def __repr__(self) -> str:
        return "Shock summary (importance-weighted)\n" + self.stats.to_string(
            float_format=lambda v: f"{v:.6g}"
        )


def shock_summary(
    shares,
    shocks,
    *,
    weights=None,
    sector_cluster=None,
    shock_controls=None,
) -> ShockSummary:
    """Describe the shocks as the shift-level "observations" of the design.

    Each shock carries an importance weight proportional to the average
    exposure ``s_n = sum_l e_l s_ln / sum_l e_l`` (``e_l``: regression
    weights). A small effective number of shocks ``1 / sum_n w_n^2`` warns that
    a few shocks drive the estimate (BHJ 2025, checklist step 5; the analogue
    of Table 1 in Borusyak, Hull and Jaravel, 2022).

    Parameters
    ----------
    shares:
        Locations x sectors share matrix.
    shocks:
        One value per sector (aligned by label when labelled).
    weights:
        Regression weights of the locations (one per row of ``shares``).
    sector_cluster:
        One cluster label per sector (e.g. 3-digit industries); adds the
        effective number of clusters.
    shock_controls:
        Sector-level controls; adds statistics of the shocks residualised on
        a constant and these controls (weighted by ``s_n``), the variation the
        design uses once the controls are included.

    Notes
    -----
    Weighted SDs and percentiles follow Stata's conventions for analytic
    weights. Sectors with zero total exposure are left out.
    """
    sh = _as_frame(shares)
    g = align_shocks(sh, shocks)
    s_n = _importance(sh, weights)
    keep = s_n > 0
    if not keep.any():
        raise ValueError("no sector has positive exposure")
    s = s_n[keep]
    gk = g[keep]
    w = s / s.sum()
    table = pd.DataFrame({"s_n": s, "weight": w, "g": gk}, index=sh.columns[keep])
    table.index.name = "sector"
    stats = {"n_shocks": int(keep.sum())}
    stats.update(_describe(gk, w))
    stats["effective_n_shocks"] = float(1.0 / np.sum(w**2))
    stats["largest_weight"] = float(w.max())
    if sector_cluster is not None:
        cl = np.asarray(sector_cluster)
        if cl.shape[0] != sh.shape[1]:
            raise ValueError("sector_cluster must have one label per column of shares")
        wc = pd.Series(w).groupby(cl[keep], sort=False).sum().to_numpy()
        stats["n_clusters"] = int(wc.size)
        stats["effective_n_clusters"] = float(1.0 / np.sum(wc**2))
        stats["largest_cluster_weight"] = float(wc.max())
    if shock_controls is not None:
        q = _sector_matrix(sh, shock_controls, "q").to_numpy()[keep]
        z = np.column_stack([np.ones(gk.size), q])
        gr = wls_residuals(gk, z, s)
        table["g_resid"] = gr
        stats.update({f"{k}_resid": v for k, v in _describe(gr, w).items()})
    return ShockSummary(table=table, stats=pd.Series(stats, dtype=float))


def balance_shocks(
    shares,
    shocks,
    covariates,
    *,
    weights=None,
    shock_controls=None,
    sector_cluster=None,
    small_sample: str = "none",
) -> pd.DataFrame:
    """Shock-level balance tests (BHJ 2025, checklist step 6).

    Regresses each sector-level covariate (e.g. pre-period sector
    characteristics that may proxy for unobservables) on the shock, with a
    constant and any shock-level controls, weighted by average exposure
    ``s_n``. Shocks that are as-good-as-random should not predict them.

    Parameters
    ----------
    covariates:
        DataFrame with one row per sector (indexed by sector label, or in the
        order of the share columns) and one column per covariate. Missing
        values drop that sector for that covariate.
    weights, shock_controls, sector_cluster:
        As in :func:`shock_summary`. Standard errors are
        heteroskedasticity-robust, clustered by ``sector_cluster`` when given.
    small_sample:
        ``"none"`` (default) or ``"stata"``, the corrections of Stata's
        ``regress`` (``G/(G-1) (N-1)/(N-K)`` with clusters, ``N/(N-K)``
        without; ``K`` counts the shock, the constant and the controls).

    Returns
    -------
    DataFrame indexed by covariate with columns ``coef``, ``se``, ``p`` and
    ``n_shocks``.
    """
    if small_sample not in ("none", "stata"):
        raise ValueError("small_sample must be 'none' or 'stata'")
    sh = _as_frame(shares)
    g = align_shocks(sh, shocks)
    s_n = _importance(sh, weights)
    cov = _sector_matrix(sh, covariates, "cov")
    q = None if shock_controls is None else _sector_matrix(sh, shock_controls, "q").to_numpy()
    cl = np.arange(sh.shape[1]) if sector_cluster is None else np.asarray(sector_cluster)
    if cl.shape[0] != sh.shape[1]:
        raise ValueError("sector_cluster must have one label per column of shares")
    rows = {}
    for name in cov.columns:
        c = cov[name].to_numpy()
        ok = (s_n > 0) & ~np.isnan(c) & ~np.isnan(g)
        if q is not None:
            ok &= ~np.isnan(q).any(axis=1)
        s = s_n[ok]
        z = np.ones((ok.sum(), 1)) if q is None else np.column_stack([np.ones(ok.sum()), q[ok]])
        gt = wls_residuals(g[ok], z, s)
        ct = wls_residuals(c[ok], z, s)
        sgg = float(np.sum(s * gt * gt))
        if sgg <= 0:
            raise ValueError("the shocks have no variation after the shock-level controls")
        b = float(np.sum(s * gt * ct) / sgg)
        u = ct - b * gt
        sc = pd.Series(s * gt * u).groupby(cl[ok], sort=False).sum().to_numpy()
        ssc = 1.0
        if small_sample == "stata":
            n_k, k_par = int(ok.sum()), 1 + np.linalg.matrix_rank(z)
            if sector_cluster is not None:
                ssc = len(sc) / (len(sc) - 1) * (n_k - 1) / (n_k - k_par)
            else:
                ssc = n_k / (n_k - k_par)
        se = float(np.sqrt(np.sum(sc**2) * ssc) / sgg)
        rows[name] = {
            "coef": b,
            "se": se,
            "p": norm_sf2(b / se) if se > 0 else np.nan,
            "n_shocks": int(ok.sum()),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "covariate"
    return out


def balance_units(
    data: pd.DataFrame,
    covariates: Sequence[str],
    *,
    shares,
    shocks,
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    absorb=None,
    shock_controls=None,
    shock_constant: bool = False,
    sector_cluster=None,
) -> pd.DataFrame:
    """Location-level balance tests with exposure-robust standard errors.

    Regresses each location-level covariate (lagged outcomes for a pre-trend
    test, predetermined characteristics, placebo outcomes) on the shift-share
    instrument ``shares @ shocks`` and the controls. Standard errors come from
    the equivalent shock-level regression (Borusyak, Hull and Jaravel, 2022),
    so they account for locations with similar shares having correlated
    errors (BHJ 2025, checklist steps 6 and 7).

    The arguments are those of :func:`ssiv.shock_level_iv`. Returns a
    DataFrame indexed by covariate with ``coef``, ``se``, ``p`` and the
    number of observations and shocks used.
    """
    sh = _design._shares_frame(shares, data)
    g = align_shocks(sh, shocks)
    z = sh.to_numpy(float) @ g
    rows = {}
    checked = False
    for c in covariates:
        r = _shock_level_iv(
            data,
            y=c,
            endog=z,
            shares=sh,
            shocks=g,
            controls=controls,
            categorical=categorical,
            intercept=intercept,
            weights=weights,
            absorb=absorb,
            shock_controls=shock_controls,
            shock_constant=shock_constant,
            sector_cluster=sector_cluster,
            alpha=0.05,
            beta0=0.0,
            stacklevel=None if checked else 4,
        )
        checked = True
        rows[c if isinstance(c, str) else f"cov{len(rows)}"] = {
            "coef": r.beta,
            "se": r.se,
            "p": r.p,
            "n_obs": r.n_obs,
            "n_shocks": r.n_shocks,
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "covariate"
    return out


class HeterogeneityWeights(NamedTuple):
    units: pd.Series
    shocks: pd.Series


def heterogeneity_weights(shares, *, shock_variance=None, weights=None) -> HeterogeneityWeights:
    """Implicit weights on locations and shocks under heterogeneous effects.

    With as-good-as-random, mutually uncorrelated shocks of variance
    ``sigma_k^2`` and a common first-stage slope, a shift-share IV averages
    heterogeneous effects ``beta_lk`` with weights proportional to
    ``e_l s_lk^2 sigma_k^2`` (BHJ 2025, Appendix A.2). Summed over sectors this
    gives each location's weight (higher for locations concentrated in few
    sectors); summed over locations, each shock's weight (higher for large
    sectors whose shares are unequal across locations). Both are normalised to
    sum to one.

    Parameters
    ----------
    shock_variance:
        Variance of each shock (one per sector); defaults to equal variances.
    weights:
        Regression weights of the locations.
    """
    sh = _as_frame(shares)
    a = sh.to_numpy(float)
    e = np.ones(a.shape[0]) if weights is None else np.asarray(weights, float)
    if e.shape != (a.shape[0],):
        raise ValueError("weights must have one value per row of shares")
    v = np.ones(a.shape[1]) if shock_variance is None else align_shocks(sh, shock_variance)
    if np.any(v < 0):
        raise ValueError("shock_variance must be non-negative")
    m = e[:, None] * a**2 * v[None, :]
    tot = m.sum()
    if tot <= 0:
        raise ValueError("all weights are zero")
    return HeterogeneityWeights(
        units=pd.Series(m.sum(axis=1) / tot, index=sh.index, name="unit_weight"),
        shocks=pd.Series(m.sum(axis=0) / tot, index=sh.columns, name="shock_weight"),
    )
