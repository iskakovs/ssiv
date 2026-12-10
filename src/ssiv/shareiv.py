"""Estimators and tests that treat the shares as the instruments.

Under the exogenous-shares view (Goldsmith-Pinkham, Sorkin and Swift, 2020),
every share is a valid instrument and the Bartik instrument is one way of
combining them. Borusyak, Hull and Jaravel (2025, "exogenous shares"
checklist, steps 4 and 5) recommend balance tests on the influential shares,
an overidentification test, and checking the estimate against other ways of
combining the shares (2SLS, LIML, Fuller). Inference is conventional
(heteroskedasticity-robust or clustered), as appropriate when the shares are
the source of identification.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from . import _design
from . import formula as _formula
from ._linalg import independent_columns
from ._stats import chi2_sf, norm_crit, norm_sf2
from .instrument import align_shocks

Estimator = Literal["2sls", "liml", "fuller"]
SmallSample = Literal["stata", "none"]


@dataclass
class ShareIVResult:
    """IV estimate with all shares as instruments, and overidentification tests.

    ``hansen_j`` is the robust (or clustered) overidentification statistic of
    two-step efficient GMM with the weight matrix from 2SLS residuals (as
    reported by Stata's ``ivreg2`` with ``robust``); it is ``NaN`` when that
    matrix is singular (more instruments than clusters or observations).
    ``sargan`` assumes homoskedasticity. Both use 2SLS residuals whatever the
    estimator, have ``overid_df = n_instruments - 1`` degrees of freedom and
    over-reject when instruments are many relative to the sample.
    ``first_stage_f`` is the homoskedastic first-stage F of all shares jointly.
    """

    estimator: str
    beta: float
    se: float
    p: float
    ci_low: float
    ci_high: float
    kappa: float
    n: int
    n_instruments: int
    n_instruments_dropped: int
    first_stage_f: float
    sargan: float
    sargan_p: float
    hansen_j: float
    hansen_j_p: float
    overid_df: int
    alpha: float
    beta0: float
    notes: list[str] = field(default_factory=list)
    name: str | None = None

    def to_latex(self, **kwargs) -> str:
        """This result as a LaTeX table (see :func:`ssiv.regression_table`)."""
        from .tables import regression_table

        return regression_table([self], format="latex", **kwargs)

    def to_markdown(self, **kwargs) -> str:
        """This result as a Markdown table (see :func:`ssiv.regression_table`)."""
        from .tables import regression_table

        return regression_table([self], format="markdown", **kwargs)

    def summary(self) -> pd.Series:
        keys = [
            "beta",
            "se",
            "p",
            "ci_low",
            "ci_high",
            "kappa",
            "n",
            "n_instruments",
            "first_stage_f",
            "sargan",
            "sargan_p",
            "hansen_j",
            "hansen_j_p",
            "overid_df",
        ]
        return pd.Series({k: getattr(self, k) for k in keys})

    def __repr__(self) -> str:
        head = f"Share-instrument IV ({self.estimator.upper()})\n"
        body = self.summary().to_string(float_format=lambda v: f"{v:.6g}")
        tail = "".join(f"\nNote: {n}" for n in self.notes)
        return head + body + tail


@dataclass
class _Prepared:
    y: np.ndarray  # sqrt(w)-scaled, partialled-out outcome
    x: np.ndarray  # sqrt(w)-scaled, partialled-out treatment
    s: np.ndarray  # sqrt(w)-scaled, partialled-out shares (n x K)
    n: int
    p_exog: int
    p_exog_cluster: int
    codes: np.ndarray | None
    n_groups: int


def _prepare(
    data, *, y, endog, shares, controls, categorical, intercept, weights, region_cluster, absorb
):
    d = _design.build(
        data,
        y=y,
        endog=endog,
        shares=shares,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
        region_cluster=region_cluster,
    )
    part = d.part
    sw = part.sw
    s_raw = d.shares
    st = part.resid(s_raw)
    codes, n_groups = None, 0
    if d.region_cluster is not None:
        codes, uniq = pd.factorize(d.region_cluster)
        n_groups = len(uniq)
    prep = _Prepared(
        y=sw * part.resid(d.y),
        x=sw * part.resid(d.endog),
        s=sw[:, None] * st,
        n=d.n,
        p_exog=d.k_controls(),
        p_exog_cluster=d.k_controls(cluster=True),
        codes=codes,
        n_groups=n_groups,
    )
    return prep, s_raw * sw[:, None]


def _usable(s: np.ndarray, s_raw: np.ndarray) -> np.ndarray:
    """Share columns with variation left after the controls, minus collinear ones."""
    norm = np.linalg.norm(s, axis=0)
    norm_raw = np.linalg.norm(s_raw, axis=0)
    keep = norm > 1e-7 * np.maximum(norm_raw, np.finfo(float).tiny)
    idx = np.flatnonzero(keep)
    if idx.size:
        ind = independent_columns(s[:, idx])
        keep[idx[~ind]] = False
    return keep


def _cluster_rows(m: np.ndarray, codes: np.ndarray | None, n_groups: int) -> np.ndarray:
    if codes is None:
        return m
    out = np.zeros((n_groups,) + m.shape[1:])
    np.add.at(out, codes, m)
    return out


def _corr(pr: _Prepared, k_reg: int, small_sample: str) -> float:
    if small_sample == "none":
        return 1.0
    n = pr.n
    if pr.codes is not None:
        g = pr.n_groups
        k_cl = k_reg - (pr.p_exog - pr.p_exog_cluster)
        return g / (g - 1) * (n - 1) / (n - k_cl)
    return n / (n - k_reg)


def _kclass(pr: _Prepared, q: np.ndarray, kappa: float, small_sample: str):
    """k-class estimate and robust variance with orthonormal instrument basis ``q``."""
    x, y = pr.x, pr.y
    px = q @ (q.T @ x)
    py = q @ (q.T @ y)
    xx, xpx = float(x @ x), float(x @ px)
    den = xx - kappa * (xx - xpx)
    num = float(x @ y) - kappa * (float(x @ y) - float(x @ py))
    if den == 0:
        raise ValueError("no first stage: the instruments do not predict the treatment")
    beta = num / den
    e = y - beta * x
    xh = (1 - kappa) * x + kappa * px
    sc = _cluster_rows(xh * e, pr.codes, pr.n_groups)
    var = float(np.sum(sc**2)) / den**2 * _corr(pr, pr.p_exog + 1, small_sample)
    return beta, float(np.sqrt(var)), e


def _liml_kappa(pr: _Prepared, q: np.ndarray) -> float:
    w = np.column_stack([pr.y, pr.x])
    a = w.T @ w
    pw = q @ (q.T @ w)
    b = a - w.T @ pw
    ev = np.linalg.eigvals(np.linalg.solve(b, a))
    return float(np.min(ev.real))


def share_iv(
    data: pd.DataFrame,
    formula: str | None = None,
    *,
    y=None,
    endog=None,
    shares,
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    absorb=None,
    region_cluster=None,
    estimator: Estimator = "2sls",
    fuller: float = 1.0,
    small_sample: SmallSample = "stata",
    alpha: float = 0.05,
    beta0: float = 0.0,
) -> ShareIVResult:
    """IV regression using every share as a separate instrument.

    Parameters
    ----------
    formula:
        Alternative to ``y``, ``endog``, ``controls``, ``categorical`` and
        ``absorb``, in fixest/pyfixest syntax: ``"y ~ c1 | region | x ~ 1"``. Terms are
        column names, ``C(var)`` or ``i(var)`` for categorical controls, ``0``
        or ``-1`` to drop the intercept; the optional fixed-effects part takes
        ``a + b`` and interactions ``a^b``. The formula may also come first and
        the data second, as in pyfixest.
        The instruments are the shares, so the IV part needs no instrument.
    estimator:
        ``"2sls"``, ``"liml"`` or ``"fuller"`` (Fuller's modification of LIML
        with constant ``fuller``; 1 gives an approximately unbiased estimator).
        With many shares relative to the sample, 2SLS is biased toward OLS;
        LIML and Fuller are robust to many instruments.
    region_cluster:
        Cluster variable for standard errors and the Hansen J statistic;
        otherwise heteroskedasticity-robust.
    small_sample:
        ``"stata"`` scales the variance by ``n/(n-k)`` (or
        ``G/(G-1) (n-1)/(n-k)`` with clusters); ``"none"`` does not.

    Notes
    -----
    Shares with no variation after the controls, or collinear with earlier
    shares (e.g. one share when shares sum to one and there is an
    intercept), are dropped.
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
    if estimator not in ("2sls", "liml", "fuller"):
        raise ValueError("estimator must be '2sls', 'liml' or 'fuller'")
    if small_sample not in ("stata", "none"):
        raise ValueError("small_sample must be 'stata' or 'none'")
    pr, s_raw = _prepare(
        data,
        y=y,
        endog=endog,
        shares=shares,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
        region_cluster=region_cluster,
    )
    keep = _usable(pr.s, s_raw)
    n_l = int(keep.sum())
    notes: list[str] = []
    if n_l == 0:
        raise ValueError("no share has variation after the controls")
    if pr.n - n_l - pr.p_exog <= 0:
        raise ValueError("more instruments and controls than observations")
    zs = pr.s[:, keep]
    q, _ = np.linalg.qr(zs)

    if estimator == "2sls":
        kappa = 1.0
    else:
        kappa = _liml_kappa(pr, q)
        if estimator == "fuller":
            kappa -= fuller / (pr.n - n_l - pr.p_exog)
    beta, se, _ = _kclass(pr, q, kappa, small_sample)
    zc = norm_crit(alpha)

    # First-stage F (homoskedastic), Sargan and Hansen J from 2SLS residuals.
    px = q @ (q.T @ pr.x)
    xpx = float(pr.x @ px)
    rss = float(pr.x @ pr.x) - xpx
    df_r = pr.n - n_l - pr.p_exog
    f_first = (xpx / n_l) / (rss / df_r) if rss > 0 else np.inf
    b2, _, e2 = _kclass(pr, q, 1.0, "none")
    dfo = n_l - 1
    sargan = sargan_p = hansen = hansen_p = np.nan
    if dfo > 0:
        pe = q @ (q.T @ e2)
        sargan = pr.n * float(e2 @ pe) / float(e2 @ e2)
        sargan_p = chi2_sf(sargan, dfo)
        sc = _cluster_rows(zs * e2[:, None], pr.codes, pr.n_groups)
        omega = sc.T @ sc
        n_eff = pr.n_groups if pr.codes is not None else pr.n
        if n_eff > n_l and np.linalg.matrix_rank(omega) == n_l:
            zx = zs.T @ pr.x
            zy = zs.T @ pr.y
            oi_zx = np.linalg.solve(omega, zx)
            b_gmm = float(oi_zx @ zy) / float(oi_zx @ zx)
            gbar = zs.T @ (pr.y - b_gmm * pr.x)
            hansen = float(gbar @ np.linalg.solve(omega, gbar))
            hansen_p = chi2_sf(hansen, dfo)
        else:
            notes.append(
                "Hansen J not computed: more instruments than "
                + ("clusters" if pr.codes is not None else "observations")
            )
    n_drop = int((~keep).sum())
    if n_drop:
        notes.append(f"{n_drop} share(s) dropped (no variation after controls, or collinear)")
    if n_l > 0.1 * pr.n:
        notes.append(
            "many instruments relative to the sample: 2SLS is biased toward OLS and the "
            "overidentification tests over-reject; compare with LIML or Fuller"
        )
    t = (beta - beta0) / se if se > 0 else np.inf
    return ShareIVResult(
        estimator=estimator,
        beta=beta,
        se=se,
        p=norm_sf2(t),
        ci_low=beta - zc * se,
        ci_high=beta + zc * se,
        kappa=kappa,
        n=pr.n,
        n_instruments=n_l,
        n_instruments_dropped=n_drop,
        first_stage_f=f_first,
        sargan=sargan,
        sargan_p=sargan_p,
        hansen_j=hansen,
        hansen_j_p=hansen_p,
        overid_df=dfo,
        alpha=alpha,
        beta0=beta0,
        notes=notes,
        name=endog if isinstance(endog, str) else None,
    )


def compare_share_estimators(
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
    region_cluster=None,
    fuller: float = 1.0,
    small_sample: SmallSample = "stata",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """OLS, the Bartik IV and other ways of combining the share instruments.

    One row each for OLS, the shift-share (Bartik) IV with ``shocks``, and
    2SLS, LIML and Fuller with all shares as instruments, with conventional
    robust (or clustered) standard errors. Under exogenous shares all IV rows
    estimate the same parameter when effects are homogeneous, so large
    differences point to invalid shares or heterogeneous effects (BHJ 2025,
    exogenous-shares checklist step 5). The overidentification tests are in
    the ``attrs`` of the result (``sargan_p``, ``hansen_j_p``).

    Parameters
    ----------
    formula:
        Alternative to ``y``, ``endog``, ``controls``, ``categorical`` and
        ``absorb``: ``"y ~ c1 | region | x ~ z"`` (see :func:`reg_ss`). A
        named instrument column is checked against ``shares @ shocks``.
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
    sh = _design._shares_frame(shares, data)
    g = align_shocks(sh, shocks)
    pr, s_raw = _prepare(
        data,
        y=y,
        endog=endog,
        shares=sh,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
        region_cluster=region_cluster,
    )
    zc = norm_crit(alpha)
    rows = {}
    b, se, _ = _kclass(pr, np.zeros((pr.n, 0)), 0.0, small_sample)
    rows["OLS"] = (b, se)
    zb = pr.s @ g
    nb = np.linalg.norm(zb)
    if nb == 0:
        raise ValueError("the Bartik instrument has no variation after the controls")
    b, se, _ = _kclass(pr, (zb / nb)[:, None], 1.0, small_sample)
    rows["Bartik IV"] = (b, se)
    common = dict(
        y=y,
        endog=endog,
        shares=sh,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
        region_cluster=region_cluster,
        small_sample=small_sample,
        alpha=alpha,
    )
    last = None
    for name, est in (("2SLS", "2sls"), ("LIML", "liml"), ("Fuller", "fuller")):
        r = share_iv(data, estimator=est, fuller=fuller, **common)
        rows[name] = (r.beta, r.se)
        last = r
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["beta", "se"])
    out["ci_low"] = out["beta"] - zc * out["se"]
    out["ci_high"] = out["beta"] + zc * out["se"]
    out.index.name = "estimator"
    out.attrs.update(
        n_instruments=last.n_instruments,
        sargan=last.sargan,
        sargan_p=last.sargan_p,
        hansen_j=last.hansen_j,
        hansen_j_p=last.hansen_j_p,
        overid_df=last.overid_df,
        notes=last.notes,
    )
    return out


def balance_shares(
    data: pd.DataFrame,
    covariates: Sequence[str],
    *,
    shares,
    sectors=None,
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    absorb=None,
    region_cluster=None,
    small_sample: SmallSample = "stata",
) -> pd.DataFrame:
    """Balance tests for individual shares (BHJ 2025, exogenous-shares step 4).

    Regresses each covariate (pre-period outcomes, baseline characteristics,
    placebo outcomes) on one share at a time, with the controls. Under share
    exogeneity no share should predict them. To limit multiple testing, focus
    on the shares with the largest Rotemberg weights, e.g.
    ``sectors=rotemberg_result.top(5).index``.

    Returns a DataFrame indexed by (sector, covariate) with ``coef``, ``se``
    (robust, or clustered by ``region_cluster``), ``p`` and ``n``.
    """
    sh = _design._shares_frame(shares, data)
    if sectors is not None:
        cols = list(sectors)
        missing = [c for c in cols if c not in sh.columns]
        if missing:
            raise KeyError(f"sectors not in shares: {missing[:3]}")
        sh = sh[cols]
    if small_sample not in ("stata", "none"):
        raise ValueError("small_sample must be 'stata' or 'none'")
    rows = {}
    for c in covariates:
        d = _design.build(
            data,
            y=c,
            shares=sh,
            controls=controls,
            categorical=categorical,
            intercept=intercept,
            weights=weights,
            absorb=absorb,
            region_cluster=region_cluster,
        )
        part = d.part
        w = d.w
        yt = part.resid(d.y)
        st = part.resid(d.shares)
        ss = np.sum(w[:, None] * st * st, axis=0)
        n = d.n
        k_reg = d.k_controls() + 1
        if d.region_cluster is not None:
            codes, uniq = pd.factorize(d.region_cluster)
            g = len(uniq)
            k_cl = d.k_controls(cluster=True) + 1
            corr = g / (g - 1) * (n - 1) / (n - k_cl) if small_sample == "stata" else 1.0
        else:
            codes, g = None, 0
            corr = n / (n - k_reg) if small_sample == "stata" else 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.where(ss > 0, (st.T @ (w * yt)) / ss, np.nan)
            u = yt[:, None] - st * np.nan_to_num(b)[None, :]
            sc = _cluster_rows(w[:, None] * st * u, codes, g)
            se = np.sqrt(np.sum(sc**2, axis=0) / ss**2 * corr)
        name = c if isinstance(c, str) else f"cov{len(rows)}"
        for j, sector in enumerate(sh.columns):
            pv = norm_sf2(b[j] / se[j]) if se[j] > 0 else np.nan
            rows[(sector, name)] = {"coef": b[j], "se": se[j], "p": pv, "n": n}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["sector", "covariate"])
    return out
