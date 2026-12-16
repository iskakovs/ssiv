"""Shock-level estimation (Borusyak, Hull and Jaravel, 2022).

The location-level shift-share IV estimate equals an IV regression across
shocks (sectors) of exposure-weighted averages of residualised outcomes and
treatments on the shocks, weighted by total exposure ``s_n``. Inference at the
shock level is then valid under quasi-random assignment of shocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import _design
from . import formula as _formula
from ._linalg import wls_residuals
from .inference import format_set, quadratic_set, set_hull
from .instrument import align_shocks

_ND = NormalDist()


def aggregate(
    data: pd.DataFrame,
    *,
    shares,
    variables: dict | Sequence[str],
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    absorb=None,
) -> pd.DataFrame:
    """Exposure-weighted shock-level aggregates (the ``ssaggregate`` step).

    For each variable ``v`` (residualised on the controls with weights ``e_l``)
    returns ``v_n = sum_l e_l s_ln v_l / s_n`` with ``s_n = sum_l e_l s_ln``.
    The result has one row per sector, a column ``s_n`` and one column per
    variable. Sectors with zero total exposure are dropped.
    """
    return _aggregate(
        data,
        shares=shares,
        variables=variables,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
    )[0]


def _aggregate(data, *, shares, variables, controls, categorical, intercept, weights, absorb=None):
    """:func:`aggregate`, also returning the design (for checks on the sample used)."""
    items = list(variables.items()) if isinstance(variables, dict) else [(v, v) for v in variables]
    if not items:
        raise ValueError("give at least one variable to aggregate")
    cols = {}
    for name, v in items:
        col = data[v] if isinstance(v, str) else pd.Series(np.asarray(v, float), index=data.index)
        if len(col) != len(data):
            raise ValueError(f"variable '{name}' must have one value per row of data")
        cols[name] = col.astype(float)
    complete = pd.DataFrame(cols).notna().all(axis=1).to_numpy()
    # Mark rows with any missing variable through the first variable, so the
    # design drops them together with rows missing controls, weights or shares.
    first = cols[items[0][0]].where(complete)
    d = _design.build(
        data,
        y=first,
        shares=shares,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
    )
    sh = d.shares
    s_n = sh.T @ d.w
    out = {"s_n": s_n}
    for name, col in cols.items():
        vd = d.part.resid(col.to_numpy()[d.rows])
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = (sh.T @ (d.w * vd)) / s_n
    df = pd.DataFrame(out, index=pd.Index(d.sector_names, name="sector"))
    return df.loc[df["s_n"] > 0], d


@dataclass
class ShockLevelResult:
    """Shock-level IV estimate with exposure-robust inference.

    ``first_stage_coef``, ``first_stage_se`` and ``first_stage_f`` describe the
    shift-share first stage: the location-level regression of the treatment on
    the instrument, with its exposure-robust standard error from the equivalent
    shock-level IV regression (the "SSIV first-stage F" of Borusyak, Hull and
    Jaravel, 2022, Table 4). ``shock_first_stage_f`` is the F-statistic of the
    shock-level first stage itself (aggregated treatment on the shocks).

    ``null_ci_low``, ``null_ci_high`` and ``null_p`` give the null-imposed
    confidence set and the p-value of ``beta = beta0``: the AKM0 construction
    of Adão, Kolesár and Morales (2019, Remark 6), an Anderson-Rubin-type test
    inverted in closed form, computed from the shock-level scores. It stays
    valid when the instrument is weak, and it needs no regression on the share
    matrix, so it is also available when that matrix is nearly singular.
    ``null_set`` holds the exact set (it can be two disjoint rays; the
    ``null_ci_*`` fields then give the interval spanning both).
    """

    beta: float
    se: float
    p: float
    ci_low: float
    ci_high: float
    first_stage_coef: float
    first_stage_se: float
    first_stage_f: float
    n_shocks: int
    effective_n_shocks: float
    largest_weight: float
    alpha: float
    data: pd.DataFrame
    n_obs: int | None = None
    notes: list[str] = field(default_factory=list)
    name: str | None = None
    shock_first_stage_f: float | None = None
    null_ci_low: float = float("nan")
    null_ci_high: float = float("nan")
    null_p: float = float("nan")
    null_set: list[tuple[float, float]] | None = None

    def to_latex(self, **kwargs) -> str:
        """This result as a LaTeX table (see :func:`ssiv.regression_table`)."""
        from .tables import regression_table

        return regression_table([self], format="latex", **kwargs)

    def to_markdown(self, **kwargs) -> str:
        """This result as a Markdown table (see :func:`ssiv.regression_table`)."""
        from .tables import regression_table

        return regression_table([self], format="markdown", **kwargs)

    def summary(self) -> pd.Series:
        return pd.Series(
            {
                "beta": self.beta,
                "se": self.se,
                "p": self.p,
                "ci_low": self.ci_low,
                "ci_high": self.ci_high,
                "null_p": self.null_p,
                "null_ci_low": self.null_ci_low,
                "null_ci_high": self.null_ci_high,
                "first_stage_coef": self.first_stage_coef,
                "first_stage_se": self.first_stage_se,
                "first_stage_F": self.first_stage_f,
                "n_obs": self.n_obs,
                "n_shocks": self.n_shocks,
                "effective_n_shocks": self.effective_n_shocks,
                "largest_weight": self.largest_weight,
            }
        )

    def __repr__(self) -> str:
        body = self.summary().to_string(float_format=lambda v: f"{v:.6g}")
        if self.null_set is not None and len(self.null_set) > 1:
            body += f"\nnull-imposed set: {format_set(self.null_set, digits=6)}"
        tail = "".join(f"\nNote: {n}" for n in self.notes)
        return "Shock-level IV (Borusyak, Hull and Jaravel)\n" + body + tail


def shock_level_iv(
    data: pd.DataFrame,
    formula: str | None = None,
    *,
    y=None,
    endog=None,
    shares,
    shocks,
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    absorb=None,
    shock_controls: pd.DataFrame | np.ndarray | None = None,
    shock_constant: bool = False,
    sector_cluster=None,
    alpha: float = 0.05,
    beta0: float = 0.0,
    small_sample: str = "none",
) -> ShockLevelResult:
    """IV regression at the level of shocks.

    Regresses exposure-weighted outcome averages on treatment averages,
    instrumented by the shocks, with weights ``s_n``. Without shock-level
    controls the point estimate is numerically identical to the
    location-level IV estimate with instrument ``shares @ shocks``.

    Parameters
    ----------
    formula:
        Alternative to ``y``, ``endog``, ``controls``, ``categorical`` and
        ``absorb``, in fixest/pyfixest syntax: ``"y ~ c1 | region | x ~ z"``. Terms are
        column names, ``C(var)`` or ``i(var)`` for categorical controls, ``0``
        or ``-1`` to drop the intercept; the optional fixed-effects part takes
        ``a + b`` and interactions ``a^b``. The formula may also come first and
        the data second, as in pyfixest.
        The instrument is built from ``shares`` and ``shocks``; if the formula
        names an instrument column, it is checked against ``shares @ shocks``.
    shock_controls:
        Sector-level controls ``q_n`` (one row per column of ``shares``). For
        the equivalence to hold, include their exposure-weighted versions
        ``shares @ q`` among the location-level controls.
    shock_constant:
        Add a constant at the shock level. With incomplete shares, combine it
        with the sum of shares as a location-level control
        (:func:`ssiv.share_sum`).
    sector_cluster:
        Cluster labels for sectors (e.g. 3-digit industries); otherwise
        heteroskedasticity-robust standard errors at the shock level.
    absorb:
        Location-level fixed effects to absorb (see :func:`ssiv.reg_ss`).
    small_sample:
        ``"none"`` (default, as in Borusyak, Hull and Jaravel's tables) or
        ``"stata"``: multiply variances by ``G/(G-1) (N-1)/(N-K)`` with
        clusters, or ``N/(N-K)`` without, where ``N`` is the number of shocks
        and ``K`` the number of shock-level regressors (treatment, constant
        and shock controls), as Stata's ``regress`` or ``ivreg2, small``.

    Notes
    -----
    Standard errors use no small-sample correction unless asked. Warns
    (:class:`ssiv.IncompleteSharesWarning`) when the shares do not sum to a
    constant and their sum is not among the location-level controls.
    """
    data, _kw, _zname = _formula.resolve(
        data,
        formula,
        "shocks",
        y=y,
        endog=endog,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        absorb=absorb,
    )
    y, endog, controls, categorical, intercept, absorb = (
        _kw[k] for k in ("y", "endog", "controls", "categorical", "intercept", "absorb")
    )
    _formula.check_instrument(data, _zname, shares, shocks)
    return _shock_level_iv(
        data,
        y=y,
        endog=endog,
        shares=shares,
        shocks=shocks,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
        shock_controls=shock_controls,
        shock_constant=shock_constant,
        sector_cluster=sector_cluster,
        alpha=alpha,
        beta0=beta0,
        small_sample=small_sample,
        stacklevel=4,
    )


def _shock_level_iv(
    data,
    *,
    y,
    endog,
    shares,
    shocks,
    controls,
    categorical,
    intercept,
    weights,
    absorb,
    shock_controls,
    shock_constant,
    sector_cluster,
    alpha,
    beta0,
    stacklevel: int | None,
    small_sample: str = "none",
) -> ShockLevelResult:
    if small_sample not in ("none", "stata"):
        raise ValueError("small_sample must be 'none' or 'stata'")
    sh = shares if isinstance(shares, pd.DataFrame) else pd.DataFrame(np.asarray(shares, float))
    g_all = align_shocks(sh, shocks)
    z_loc = _design._shares_frame(sh, data).to_numpy(float) @ g_all  # the instrument
    agg, d = _aggregate(
        data,
        shares=sh,
        variables={"y": y, "x": endog, "z": z_loc},
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
    )
    if stacklevel is not None:
        _design.check_share_sum(d.shares, d.part, d.w, stacklevel=stacklevel)
    pos = sh.columns.get_indexer(agg.index)
    g = g_all[pos]
    s = agg["s_n"].to_numpy()
    yb, xb = agg["y"].to_numpy(), agg["x"].to_numpy()

    q_parts = []
    if shock_constant:
        q_parts.append(np.ones((len(g), 1)))
    if shock_controls is not None:
        q = np.asarray(shock_controls, float)
        q = q.reshape(-1, 1) if q.ndim == 1 else q
        if q.shape[0] != sh.shape[1]:
            raise ValueError("shock_controls must have one row per sector")
        q_parts.append(q[pos])
    q = np.hstack(q_parts) if q_parts else None

    gt = wls_residuals(g, q, s)
    yt = wls_residuals(yb, q, s)
    xt = wls_residuals(xb, q, s)
    den = float(np.sum(s * gt * xt))
    if den == 0:
        raise ValueError("no first stage at the shock level")
    beta = float(np.sum(s * gt * yt) / den)
    eps = yt - beta * xt

    clusters = np.arange(len(g)) if sector_cluster is None else np.asarray(sector_cluster)[pos]

    def csum(v):
        return pd.Series(v).groupby(clusters, sort=False).sum().to_numpy()

    n_k = len(g)
    if small_sample == "stata":
        k_par = 1 + (np.linalg.matrix_rank(q) if q is not None else 0)
        n_cl = len(np.unique(clusters))
        if sector_cluster is not None:
            ssc = n_cl / (n_cl - 1) * (n_k - 1) / (n_k - k_par)
        else:
            ssc = n_k / (n_k - k_par)
    else:
        ssc = 1.0
    se = float(np.sqrt(np.sum(csum(s * gt * eps) ** 2) * ssc) / abs(den))
    zc = _ND.inv_cdf(1 - alpha / 2)
    t = (beta - beta0) / se
    # Null-imposed (AKM0-type) set from the shock-level scores: the residual under
    # H0: beta = b is yt - b * xt, so the test statistic is
    # (num - b den)^2 / (ssc * sum_c (ac_c - b bc_c)^2) and the set solves a quadratic.
    num = float(np.sum(s * gt * yt))
    ac, bc = csum(s * gt * yt), csum(s * gt * xt)
    null_set = quadratic_set(
        den**2 - zc**2 * ssc * float(np.sum(bc**2)),
        -2 * num * den + 2 * zc**2 * ssc * float(np.sum(ac * bc)),
        num**2 - zc**2 * ssc * float(np.sum(ac**2)),
    )
    null_lo, null_hi = set_hull(null_set)
    v0 = ssc * float(np.sum((ac - beta0 * bc) ** 2))
    t0 = (num - beta0 * den) / np.sqrt(v0) if v0 > 0 else np.inf
    # SSIV first stage (BHJ 2022, Table 4): the location-level regression of the
    # treatment on the instrument, estimated by its shock-level IV representation.
    zt = wls_residuals(agg["z"].to_numpy(), q, s)
    den_fs = float(np.sum(s * gt * zt))
    pi_z = float(np.sum(s * gt * xt) / den_fs)
    u_z = xt - pi_z * zt
    v_z = float(np.sum(csum(s * gt * u_z) ** 2) * ssc) / den_fs**2
    f_first = pi_z**2 / v_z if v_z > 0 else np.inf
    # First stage of the shock-level IV itself: x_n on g_n
    sgg = float(np.sum(s * gt * gt))
    pi = float(np.sum(s * gt * xt) / sgg)
    u = xt - pi * gt
    pi_se = float(np.sqrt(np.sum(csum(s * gt * u) ** 2) * ssc) / sgg)
    f_shock = (pi / pi_se) ** 2 if pi_se > 0 else np.inf
    wn = s / s.sum()
    agg = agg.drop(columns="z").assign(g=g)
    eff = float(1.0 / np.sum(wn**2))
    notes = []
    if f_first < 10:
        notes.append(
            "weak first stage (shock-level F < 10): use the null-imposed set "
            "(null_ci_low, null_ci_high), which remains valid with weak instruments"
        )
    if len(null_set) == 2:
        notes.append(
            f"null-imposed confidence set is two disjoint rays, {format_set(null_set, 6)}; "
            "null_ci_low and null_ci_high give the interval spanning both"
        )
    if eff < 20:
        notes.append(
            f"few effective shocks ({eff:.1f}): shock-level asymptotics may be unreliable; "
            "see shock_summary and BHJ (2025), checklist step 5"
        )
    if d.dropped_controls:
        notes.append(
            "controls collinear with the fixed effects dropped: " + ", ".join(d.dropped_controls)
        )
    return ShockLevelResult(
        beta=beta,
        se=se,
        p=2 * _ND.cdf(-abs(t)),
        ci_low=beta - zc * se,
        ci_high=beta + zc * se,
        first_stage_coef=pi_z,
        first_stage_se=float(np.sqrt(v_z)),
        first_stage_f=f_first,
        shock_first_stage_f=f_shock,
        n_shocks=len(g),
        effective_n_shocks=eff,
        largest_weight=float(wn.max()),
        alpha=alpha,
        data=agg,
        n_obs=d.n,
        notes=notes,
        name=endog if isinstance(endog, str) else None,
        null_ci_low=null_lo,
        null_ci_high=null_hi,
        null_p=2 * _ND.cdf(-abs(t0)),
        null_set=null_set,
    )
