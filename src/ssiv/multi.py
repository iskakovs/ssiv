"""Several shift-share instruments with exposure-robust inference.

Implements Appendix B.1 of Borusyak, Hull and Jaravel (2025): a just-identified
IV regression with R treatments and R shift-share instruments that may use
different shares and different shocks, as long as all shocks vary at the same
level (e.g. industries). The estimator is rewritten as a method of moments
estimator at the shock level, which gives exposure-robust standard errors.
This covers interaction terms (``a_l z_l`` is a shift-share with shares
``a_l s_lk``), direct and spillover exposure, and separate instruments for
groups of shocks (BHJ 2025, Appendices A.9 and A.10).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import _design
from . import formula as _formula
from ._linalg import wls_residuals
from ._stats import norm_crit, norm_sf2
from .instrument import align_shocks


@dataclass
class ShiftShare:
    """One shift-share instrument: shares, shocks and its shock-level controls.

    ``shock_controls`` are sector-level controls ``q_rk`` for this instrument's
    shocks (their share-weighted aggregates ``shares @ q`` should be among the
    location-level controls); ``shock_constant`` adds a constant at the shock
    level (then include this instrument's sum of shares as a control).
    """

    shares: object
    shocks: object
    shock_controls: object = None
    shock_constant: bool = False


@dataclass
class MultiShockResult:
    """Estimates and exposure-robust covariance for several shift-share IVs."""

    beta: pd.Series
    cov: pd.DataFrame
    table: pd.DataFrame
    n: int
    n_shocks: int
    effective_n_shocks: pd.Series
    alpha: float
    notes: list[str] = field(default_factory=list)

    @property
    def se(self) -> pd.Series:
        return self.table["se"]

    def to_latex(self, **kwargs) -> str:
        """This result as a LaTeX table (see :func:`ssiv.regression_table`)."""
        from .tables import regression_table

        return regression_table([self], format="latex", **kwargs)

    def to_markdown(self, **kwargs) -> str:
        """This result as a Markdown table (see :func:`ssiv.regression_table`)."""
        from .tables import regression_table

        return regression_table([self], format="markdown", **kwargs)

    def __repr__(self) -> str:
        head = (
            "Shift-share IV with several instruments (BHJ 2025, Appendix B.1)\n"
            f"Observations: {self.n}   Shocks: {self.n_shocks}\n\n"
        )
        return head + self.table.to_string(float_format=lambda v: f"{v:.6g}")


def _as_shift_share(spec) -> ShiftShare:
    if isinstance(spec, ShiftShare):
        return spec
    if isinstance(spec, Mapping):
        return ShiftShare(**spec)
    if isinstance(spec, tuple | list) and len(spec) in (2, 3):
        return ShiftShare(*spec)
    raise TypeError("each instrument must be a ShiftShare, a dict or a (shares, shocks) tuple")


def multi_shock_iv(
    data: pd.DataFrame,
    formula: str | None = None,
    *,
    y=None,
    endog=None,
    instruments: Sequence,
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    absorb=None,
    sector_cluster=None,
    alpha: float = 0.05,
    beta0: float | Sequence[float] = 0.0,
) -> MultiShockResult:
    """Just-identified IV with several shift-share instruments.

    Estimates ``y = x_1 b_1 + ... + x_R b_R + controls + e`` using instruments
    ``z_r = shares_r @ shocks_r``. The point estimate equals location-level
    IV whenever the controls include each instrument's share-weighted
    shock-level controls (and its sum of shares with ``shock_constant``).
    Standard errors are exposure-robust: they treat the shocks as the
    as-good-as-random source of variation and allow arbitrary correlation of
    the errors across locations, clustering shocks by ``sector_cluster``
    (BHJ 2025, Appendix B.1, equation 11). With one instrument this equals
    :func:`ssiv.shock_level_iv`.

    Parameters
    ----------
    formula:
        Alternative to ``y``, ``endog``, ``controls``, ``categorical`` and
        ``absorb``, in fixest/pyfixest syntax: ``"y ~ c1 | region | x1 + x2 ~ 1"``. Terms are
        column names, ``C(var)`` or ``i(var)`` for categorical controls, ``0``
        or ``-1`` to drop the intercept; the optional fixed-effects part takes
        ``a + b`` and interactions ``a^b``. The formula may also come first and
        the data second, as in pyfixest.
        The instruments come from ``instruments=``.
    endog:
        Treatment columns (names or arrays), one per instrument.
    instruments:
        One entry per treatment: a :class:`ShiftShare`, a dict with keys
        ``shares``, ``shocks`` and optionally ``shock_controls`` and
        ``shock_constant``, or a ``(shares, shocks)`` tuple. All share matrices
        must have the same sector columns (the shocks vary at the same level);
        a sector may have zero exposure in some instruments.
    sector_cluster:
        One cluster label per sector; shocks in a cluster may be correlated.
    beta0:
        Null value(s) for the p-values.

    Notes
    -----
    No small-sample correction is applied.
    """
    data, _kw, _zname = _formula.resolve(
        data,
        formula,
        "multi",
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
    endog = list(endog)
    specs = [_as_shift_share(s) for s in instruments]
    r_n = len(endog)
    if r_n == 0 or len(specs) != r_n:
        raise ValueError("give one instrument per endogenous variable (just identified)")
    frames = [_design._shares_frame(s.shares, data) for s in specs]
    cols = frames[0].columns
    for j, f in enumerate(frames[1:], start=1):
        if f.columns.equals(cols):
            continue
        if set(f.columns) == set(cols):
            frames[j] = f[cols]
        elif isinstance(f.columns, pd.RangeIndex) and f.shape[1] == len(cols):
            frames[j] = f.set_axis(cols, axis=1)
        else:
            raise ValueError("all instruments must have shares over the same sectors")
    k_n = len(cols)
    shocks = [align_shocks(f, s.shocks) for f, s in zip(frames, specs, strict=True)]

    # Rows with a missing treatment are marked missing in the outcome, so the
    # design drops them together with missing controls, weights or shares.
    ycol = _design._column(data, y, "y").astype(float)
    xcols = [_design._column(data, e, f"endog[{j}]").astype(float) for j, e in enumerate(endog)]
    complete = pd.concat(xcols, axis=1).notna().all(axis=1).to_numpy()
    allsh = pd.concat(frames, axis=1, keys=range(r_n))
    d = _design.build(
        data,
        y=ycol.where(complete),
        shares=allsh,
        controls=controls,
        categorical=categorical,
        intercept=intercept,
        weights=weights,
        absorb=absorb,
        check_shares=False,
    )
    w = d.w
    xmat = np.column_stack([c.to_numpy()[d.rows] for c in xcols])
    part = d.part
    yp = part.resid(d.y)
    xp = part.resid(xmat)
    names = [e if isinstance(e, str) else f"x{j}" for j, e in enumerate(endog)]

    notes: list[str] = []
    cl = np.arange(k_n) if sector_cluster is None else np.asarray(sector_cluster)
    if cl.shape[0] != k_n:
        raise ValueError("sector_cluster must have one label per sector")
    omega = np.zeros((r_n, r_n))
    m_vec = np.zeros(r_n)
    parts = []
    eff = {}
    warned = False
    for r in range(r_n):
        a = d.shares[:, r * k_n : (r + 1) * k_n]
        if not warned:
            warned = _design.check_share_sum(a, d.part, w, stacklevel=3)
        s_r = a.T @ w
        pos = s_r > 0
        if not pos.any():
            raise ValueError(f"instrument {r} has no exposure in the sample")
        yt = a.T @ (w * yp)
        xt = a.T @ (w[:, None] * xp)
        q_parts = []
        if specs[r].shock_constant:
            q_parts.append(np.ones((k_n, 1)))
        if specs[r].shock_controls is not None:
            sc = specs[r].shock_controls
            if isinstance(sc, pd.Series | pd.DataFrame) and not isinstance(sc.index, pd.RangeIndex):
                sc = sc.loc[cols]
            q = np.asarray(sc, float)
            q = q.reshape(-1, 1) if q.ndim == 1 else q
            if q.shape[0] != k_n:
                raise ValueError(f"shock_controls of instrument {r} need one row per sector")
            q_parts.append(q)
        q = np.hstack(q_parts)[pos] if q_parts else None
        gt = np.zeros(k_n)
        gt[pos] = wls_residuals(shocks[r][pos], q, s_r[pos])
        omega[r] = gt @ xt
        m_vec[r] = gt @ yt
        parts.append((pos, s_r, yt, xt, gt, q))
        sn = s_r[pos] / s_r[pos].sum()
        eff[names[r]] = float(1.0 / np.sum(sn**2))
    if abs(np.linalg.det(omega)) <= 1e-12 * np.prod(np.linalg.norm(omega, axis=1)):
        raise ValueError("the instruments do not identify the treatments (singular first stage)")
    beta = np.linalg.solve(omega, m_vec)

    psi = np.zeros((k_n, r_n))
    for r, (pos, s_r, yt, xt, gt, q) in enumerate(parts):
        e_bar = np.zeros(k_n)
        e_bar[pos] = (yt[pos] - xt[pos] @ beta) / s_r[pos]
        e_res = np.zeros(k_n)
        e_res[pos] = wls_residuals(e_bar[pos], q, s_r[pos])
        psi[:, r] = s_r * e_res * gt
    csum = pd.DataFrame(psi).groupby(cl, sort=False).sum().to_numpy()
    meat = csum.T @ csum
    oi = np.linalg.inv(omega)
    cov = oi @ meat @ oi.T
    se = np.sqrt(np.diag(cov))
    b0 = np.broadcast_to(np.asarray(beta0, float), (r_n,))
    zc = norm_crit(alpha)
    t = (beta - b0) / se
    table = pd.DataFrame(
        {
            "beta": beta,
            "se": se,
            "p": [norm_sf2(v) for v in t],
            "ci_low": beta - zc * se,
            "ci_high": beta + zc * se,
        },
        index=pd.Index(names, name="variable"),
    )
    n_shocks = int(np.any(np.column_stack([p[1] > 0 for p in parts]), axis=1).sum())
    return MultiShockResult(
        beta=pd.Series(beta, index=names, name="beta"),
        cov=pd.DataFrame(cov, index=names, columns=names),
        table=table,
        n=d.n,
        n_shocks=n_shocks,
        effective_n_shocks=pd.Series(eff, name="effective_n_shocks"),
        alpha=alpha,
        notes=notes,
    )
