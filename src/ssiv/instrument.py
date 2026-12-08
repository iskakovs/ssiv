"""Constructing shift-share instruments, their controls, and recovering shocks."""

from __future__ import annotations

import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._linalg import independent_columns


def _as_frame(shares) -> pd.DataFrame:
    return shares if isinstance(shares, pd.DataFrame) else pd.DataFrame(np.asarray(shares, float))


def align_shocks(shares, shocks) -> np.ndarray:
    """Shock values ordered like the share columns (by label when both are labelled).

    A missing shock is an error when the sector has nonzero shares, and is set
    to zero otherwise (it cannot affect the instrument).
    """
    sh = _as_frame(shares)
    labelled = isinstance(shares, pd.DataFrame) and not isinstance(sh.columns, pd.RangeIndex)
    if isinstance(shocks, pd.Series) and labelled:
        if shocks.index.has_duplicates:
            dup = shocks.index[shocks.index.duplicated()].unique().tolist()
            raise ValueError(f"shocks have duplicate sector labels, e.g. {dup[:3]}")
        missing = [c for c in sh.columns if c not in shocks.index]
        if missing:
            hint = ""
            extra = [c for c in shocks.index if c not in set(sh.columns)]
            if extra:
                hint = (
                    f"; the shocks have {len(extra)} label(s) not among the share columns, "
                    f"e.g. {extra[:3]} (check that both use the same sector codes and types)"
                )
            raise KeyError(f"no shock for {len(missing)} share column(s), e.g. {missing[:3]}{hint}")
        g = shocks.loc[sh.columns].to_numpy(float)
    else:
        g = np.asarray(shocks, float)
        if g.ndim != 1 or g.shape[0] != sh.shape[1]:
            raise ValueError(
                f"shocks must have one value per column of shares "
                f"({sh.shape[1]} columns, got {np.size(g)} values)"
            )
    nan = np.isnan(g)
    if nan.any():
        used = nan & (np.nan_to_num(np.abs(sh.to_numpy(float))).sum(axis=0) > 0)
        if used.any():
            names = list(sh.columns[used][:3])
            raise ValueError(
                f"{int(used.sum())} sector(s) with nonzero shares have a missing shock, "
                f"e.g. {names}; drop those share columns or supply the shocks"
            )
        g = np.where(nan, 0.0, g)
    return g


def bartik(shares, shocks) -> pd.Series:
    """Shift-share variable ``z_l = sum_n s_ln g_n``.

    ``shares`` is a regions x sectors matrix (DataFrame or array); ``shocks``
    has one value per sector. If both are labelled (DataFrame columns and a
    Series index), shocks are aligned to the share columns by label.
    """
    sh = _as_frame(shares)
    g = align_shocks(shares, shocks)
    return pd.Series(sh.to_numpy(float) @ g, index=sh.index, name="bartik")


def share_sum(shares, by=None) -> pd.Series | pd.DataFrame:
    """Sum of exposure shares per region (the "incomplete shares" control).

    With incomplete shares (rows summing to less than one), Borusyak, Hull and
    Jaravel (2022, 2025) recommend including this sum as a control.

    Parameters
    ----------
    by:
        Optional period (or group) label for each row. Returns one column per
        period, ``share_sum * (period == t)``: in panels where shocks have
        different means in different periods, the sum of shares should be
        interacted with period indicators (BHJ 2025, Appendix A.1).
    """
    sh = _as_frame(shares)
    total = pd.Series(sh.to_numpy(float).sum(axis=1), index=sh.index, name="share_sum")
    if by is None:
        return total
    lab = np.asarray(by)
    if lab.ndim != 1 or lab.shape[0] != len(total):
        raise ValueError("by must have one label per row of shares")
    cols = {f"share_sum_{v}": total.where(lab == v, 0.0) for v in pd.unique(lab)}
    return pd.DataFrame(cols, index=sh.index)


def shares_from_long(
    long: pd.DataFrame,
    *,
    unit,
    sector: str,
    share: str,
    data: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the wide share matrix from long data (one row per unit and sector).

    Parameters
    ----------
    long:
        Data with one row per (unit, sector) pair with a nonzero share; pairs
        that are absent get a share of zero.
    unit:
        Column (or list of columns, e.g. ``["region", "year"]``) identifying the
        observation the shares belong to.
    sector, share:
        Columns with the sector label and the share.
    data:
        The regression data. If given, rows are put in the order of ``data``
        (matched on the ``unit`` columns, which ``data`` must contain) and get
        its index, ready to pass as ``shares=``. Units of ``data`` absent from
        ``long`` get zero shares.

    Returns
    -------
    DataFrame with one row per unit and one column per sector (sorted).
    """
    ucols = [unit] if isinstance(unit, str) else list(unit)
    need = ucols + [sector, share]
    miss = [c for c in need if c not in long.columns]
    if miss:
        raise KeyError(f"columns not found in long: {miss}")
    dup = long.duplicated(subset=ucols + [sector])
    if dup.any():
        ex = [
            v.item() if hasattr(v, "item") else v for v in long.loc[dup, ucols + [sector]].iloc[0]
        ]
        raise ValueError(f"{int(dup.sum())} duplicated (unit, sector) pair(s), e.g. {ex}")
    wide = long.pivot_table(
        index=ucols, columns=sector, values=share, aggfunc="sum", fill_value=0.0
    ).astype(float)
    wide.columns.name = None
    if data is None:
        return wide
    dmiss = [c for c in ucols if c not in data.columns]
    if dmiss:
        raise KeyError(f"data has no column(s) {dmiss} to match the units")
    keys = pd.MultiIndex.from_frame(data[ucols]) if len(ucols) > 1 else pd.Index(data[ucols[0]])
    if keys.has_duplicates:
        raise ValueError("data has several rows for the same unit; units must be unique")
    out = wide.reindex(keys, fill_value=0.0)
    absent = ~keys.isin(wide.index)
    if absent.any():
        warnings.warn(
            f"{int(absent.sum())} unit(s) of data have no shares in long; their shares are 0",
            stacklevel=2,
        )
    return out.set_axis(data.index, axis=0)


def share_aggregate(shares, values) -> pd.DataFrame:
    """Exposure-weighted aggregates ``sum_n s_ln q_n`` of sector-level variables.

    When shocks are as-good-as-random only conditional on sector-level
    variables ``q_n`` (e.g. a skill-intensity indicator), the location-level
    regression should control for ``shares @ q`` (Borusyak, Hull and Jaravel,
    2022; BHJ 2025, checklist step 2). ``values`` is a Series or DataFrame
    indexed by sector (aligned to the share columns by label) or an array with
    one row per sector. Returns one column per variable.
    """
    sh = _as_frame(shares)
    if isinstance(values, pd.Series):
        values = values.to_frame()
    if isinstance(values, pd.DataFrame) and isinstance(shares, pd.DataFrame):
        missing = [c for c in sh.columns if c not in values.index]
        if missing:
            raise KeyError(f"no value for {len(missing)} sector(s), e.g. {missing[:3]}")
        q = values.loc[sh.columns]
        names = [f"agg_{c}" for c in q.columns]
        q = q.to_numpy(float)
    else:
        q = np.asarray(values, float)
        q = q.reshape(-1, 1) if q.ndim == 1 else q
        if isinstance(values, pd.DataFrame):
            names = [f"agg_{c}" for c in values.columns]
        else:
            names = [f"agg_{j}" for j in range(q.shape[1])]
    if q.shape[0] != sh.shape[1]:
        raise ValueError("values must have one row per column of shares")
    return pd.DataFrame(sh.to_numpy(float) @ q, index=sh.index, columns=names)


class SharesAndShocks(NamedTuple):
    shares: pd.DataFrame
    shocks: pd.Series


def from_levels(initial, national_change, national_initial=None) -> SharesAndShocks:
    """Rewrite an "apportioning" instrument as shares and shocks.

    Instruments built by allocating national changes ``dX_k`` to locations in
    proportion to their initial share of the sector,
    ``z_l = sum_k (X_lk / X_k) dX_k / X_l``, are shift-share instruments with
    shares ``X_lk / X_l`` and shocks ``dX_k / X_k`` (BHJ 2025, Appendix A.5).
    Controls, Rotemberg weights and shock-level inference should use this
    representation.

    Parameters
    ----------
    initial:
        Locations x sectors matrix of initial levels ``X_lk`` (e.g. employment).
    national_change:
        National change of each sector, ``dX_k`` (one value per column).
    national_initial:
        National initial level of each sector, ``X_k``. Defaults to the column
        sums of ``initial``.
    """
    lv = _as_frame(initial)
    a = lv.to_numpy(float)
    row = a.sum(axis=1)
    if np.any(row <= 0):
        raise ValueError("every location needs a positive initial total")
    shares = pd.DataFrame(a / row[:, None], index=lv.index, columns=lv.columns)
    d = align_shocks(lv, national_change)
    tot = a.sum(axis=0) if national_initial is None else align_shocks(lv, national_initial)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(tot > 0, d / tot, np.nan)
    return SharesAndShocks(shares, pd.Series(g, index=lv.columns, name="shock"))


def bartik_leave_out(initial, final, groups=None) -> pd.Series:
    """Bartik instrument with leave-one-out national growth rates.

    ``z_l = sum_k s_lk g_k(-l)``, with ``s_lk = X_lk / X_l`` from ``initial``
    and ``g_k(-l)`` the growth of sector k in all locations except l (or except
    l's group, e.g. its state, when ``groups`` is given). Leave-out shocks
    remove the mechanical own-observation bias when identification comes from
    exogenous shares (BHJ 2025, Appendix A.12). The result is not a
    shift-share variable in the strict sense, since the shocks vary across
    locations; shock-level inference does not apply to it.

    Parameters
    ----------
    initial, final:
        Locations x sectors matrices of levels at the start and end of the
        period, with the same layout.
    groups:
        Optional group label per location; all locations of l's group are left
        out when computing l's shocks.
    """
    x0 = _as_frame(initial)
    x1 = _as_frame(final)
    if x0.shape != x1.shape:
        raise ValueError("initial and final must have the same shape")
    a0 = x0.to_numpy(float)
    da = x1.to_numpy(float) - a0
    row = a0.sum(axis=1)
    if np.any(row <= 0):
        raise ValueError("every location needs a positive initial total")
    s = a0 / row[:, None]
    if groups is None:
        lab = np.arange(a0.shape[0])
    else:
        lab = np.asarray(groups)
        if lab.shape[0] != a0.shape[0]:
            raise ValueError("groups must have one label per location")
    codes, _ = pd.factorize(lab)
    g0 = pd.DataFrame(a0).groupby(codes).sum().to_numpy()[codes]  # own group's totals
    gd = pd.DataFrame(da).groupby(codes).sum().to_numpy()[codes]
    den = a0.sum(axis=0) - g0
    num = da.sum(axis=0) - gd
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(den > 0, num / den, np.nan)
    contrib = np.where(s > 0, s * g, 0.0)
    z = contrib.sum(axis=1)
    bad = np.isnan(contrib).any(axis=1)
    if bad.any():
        warnings.warn(
            f"{int(bad.sum())} location(s) have a positive share in a sector that exists "
            "only in their own group; their instrument is NaN",
            stacklevel=2,
        )
        z[bad] = np.nan
    return pd.Series(z, index=x0.index, name="bartik_leave_out")


def compound_shares(exposure, shares) -> pd.DataFrame:
    """Shares of a shift-share average of shift-share variables.

    If ``z*_j = sum_l e_jl z_l`` with ``z_l = sum_k s_lk g_k`` (e.g. spatial
    spillovers from neighbours' exposure), then ``z*_j = sum_k s**_jk g_k``
    with compound shares ``s** = e @ s`` and the same shocks (BHJ 2025,
    Appendix A.7). ``exposure`` is a matrix with one column per row of
    ``shares`` (aligned by label when both are DataFrames).
    """
    sh = _as_frame(shares)
    if isinstance(exposure, pd.DataFrame) and isinstance(shares, pd.DataFrame):
        e = exposure.reindex(columns=sh.index)
        if e.isna().any().any():
            raise KeyError("exposure columns must match the index of shares")
        idx = exposure.index
        e = e.to_numpy(float)
    else:
        e = np.asarray(exposure, float)
        idx = exposure.index if isinstance(exposure, pd.DataFrame) else None
    if e.ndim != 2 or e.shape[1] != sh.shape[0]:
        raise ValueError("exposure must have one column per row of shares")
    return pd.DataFrame(e @ sh.to_numpy(float), index=idx, columns=sh.columns)


def recenter(func, shocks, *, n_draws: int = 1000, strata=None, seed=None) -> pd.DataFrame:
    """Recentre a nonlinear function of shocks by permuting them.

    A nonlinear transformation of a shift-share variable (its log, a dummy for
    its bottom quartile, ...) is generally not exogenous even when the shocks
    are, because its expected value differs across locations (BHJ 2025,
    Appendix A.8). Borusyak and Hull (2023) recentre it by its expectation
    over counterfactual shock draws. Here the draws permute the observed
    shocks, within ``strata`` when given (e.g. within periods or sector
    groups); that is an assumption about how shocks could have been assigned,
    so choose the strata to match it.

    Parameters
    ----------
    func:
        Function of a shock vector (ordered like ``shocks``) returning the
        instrument, one value per location.
    shocks:
        Observed shocks (array or Series).
    n_draws:
        Number of permutations.
    strata:
        Optional stratum label per shock; shocks are permuted within strata.

    Returns
    -------
    DataFrame with columns ``instrument`` (``func`` at the observed shocks),
    ``expected`` (average over permutations) and ``recentered``
    (their difference). Use ``recentered`` as the instrument, or keep
    ``instrument`` and control for ``expected``.
    """
    g = np.asarray(shocks, float)
    if g.ndim != 1:
        raise ValueError("shocks must be one-dimensional")
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1")
    rng = np.random.default_rng(seed)
    base = func(g.copy())
    index = base.index if isinstance(base, pd.Series) else None
    z0 = np.asarray(base, float)
    if strata is None:
        groups = [np.arange(g.size)]
    else:
        lab = np.asarray(strata)
        if lab.shape[0] != g.size:
            raise ValueError("strata must have one label per shock")
        groups = [np.flatnonzero(lab == v) for v in pd.unique(lab)]
    acc = np.zeros_like(z0)
    for _ in range(n_draws):
        gp = g.copy()
        for idx in groups:
            gp[idx] = g[rng.permutation(idx)]
        acc += np.asarray(func(gp), float)
    mu = acc / n_draws
    return pd.DataFrame({"instrument": z0, "expected": mu, "recentered": z0 - mu}, index=index)


def recover_shocks(shares, x, weights=None) -> pd.Series:
    """Recover sector shocks from a shift-share variable by least squares.

    Useful when a dataset ships the aggregated instrument ``x = shares @ g``
    but not the shocks themselves. Collinear sectors get ``NaN``.
    """
    sh = _as_frame(shares)
    a = sh.to_numpy(float)
    xv = np.asarray(x, float)
    w = np.ones(len(xv)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    keep = independent_columns(a * sw[:, None])
    g = np.full(a.shape[1], np.nan)
    g[keep] = np.linalg.lstsq(a[:, keep] * sw[:, None], xv * sw, rcond=None)[0]
    return pd.Series(g, index=sh.columns, name="shock")
