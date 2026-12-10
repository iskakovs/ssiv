"""Rotemberg weights (Goldsmith-Pinkham, Sorkin and Swift, 2020).

Under the exogenous-shares view, a Bartik IV estimate pools just-identified
estimates that each use one sector's shares as the instrument. The Rotemberg
weights show which shares drive the estimate; the per-share first stages,
reduced forms and estimates support the checks in the "exogenous shares"
checklist of Borusyak, Hull and Jaravel (2025): which shares matter (step 3)
and how sensitive the estimate is to the way shares are combined (step 5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from . import _design
from . import formula as _formula
from .instrument import align_shocks

_CHUNK = 256  # share columns residualised at a time (bounds memory)


@dataclass
class RotembergResult:
    """Decomposition of a Bartik IV estimate into sector-level estimates.

    ``table`` has one row per sector with

    * ``g``: the shock;
    * ``alpha``: the Rotemberg weight;
    * ``beta``: the just-identified estimate using that sector's share as the
      only instrument, ``beta = rho / pi``;
    * ``pi`` and ``rho``: first-stage and reduced-form coefficients of the
      treatment and of the outcome on that share (with the controls);
    * ``F``: the first-stage F-statistic of that share (robust, or clustered
      by ``region_cluster``).

    By construction ``sum(alpha * beta) == beta_bartik`` (over sectors with a
    defined ``beta``). Tables aggregated with :meth:`by` keep ``g``, ``alpha``
    and ``beta`` only.
    """

    beta_bartik: float
    table: pd.DataFrame
    notes: list[str] = field(default_factory=list)

    @property
    def alpha(self) -> pd.Series:
        return self.table["alpha"]

    def top(self, k: int = 5) -> pd.DataFrame:
        """Sectors with the largest absolute Rotemberg weights."""
        idx = self.table["alpha"].abs().sort_values(ascending=False).index[:k]
        return self.table.loc[idx]

    def by(self, groups) -> RotembergResult:
        """Aggregate the weights over groups of sectors.

        With panel data, each instrument is a sector x period share; GPSS
        report weights summed over periods for each sector. ``groups`` maps
        each sector (row of ``table``) to its group: a dict or Series keyed by
        sector, or an array in the order of the rows. Returns a result whose
        table has, per group, the summed ``alpha`` and the alpha-weighted
        averages of ``beta`` and ``g`` (as in GPSS's replication code), so
        that :meth:`top` and :meth:`summary` work on the aggregated weights.
        """
        t = self.table
        if isinstance(groups, dict):
            lab = t.index.map(groups)
        elif isinstance(groups, pd.Series):
            lab = groups.reindex(t.index)
        else:
            lab = pd.Index(np.asarray(groups))
            if len(lab) != len(t):
                raise ValueError("groups must have one label per sector")
        if pd.isna(np.asarray(lab, dtype=object)).any():
            raise KeyError("every sector needs a group")
        a = t["alpha"]
        ab = (a * t["beta"]).where(t["beta"].notna(), 0.0)
        frame = pd.DataFrame(
            {"alpha": a.to_numpy(), "ab": ab.to_numpy(), "ag": (a * t["g"]).to_numpy()},
            index=pd.Index(np.asarray(lab), name="group"),
        )
        s = frame.groupby(level=0, sort=False).sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            out = pd.DataFrame(
                {
                    "g": np.where(s["alpha"] != 0, s["ag"] / s["alpha"], np.nan),
                    "alpha": s["alpha"],
                    "beta": np.where(s["alpha"] != 0, s["ab"] / s["alpha"], np.nan),
                },
                index=s.index,
            )
        return RotembergResult(beta_bartik=self.beta_bartik, table=out, notes=list(self.notes))

    def visual_iv(self) -> pd.DataFrame:
        """Data for the "visual IV" plot of reduced forms against first stages.

        One row per share with a nonzero first stage: ``pi``, ``rho``,
        ``alpha``, ``beta`` and ``weight = alpha / pi**2``. The Bartik estimate
        is the slope of a weighted regression of ``rho`` on ``pi`` through the
        origin with these weights (BHJ 2025, Appendix B.2), so with valid and
        homogeneous share instruments the points lie on a ray of slope
        ``beta_bartik``.
        """
        t = self.table
        if "pi" not in t:
            raise ValueError("visual IV data are not available for aggregated weights")
        ok = t["pi"].notna() & (t["pi"] != 0)
        v = t.loc[ok, ["pi", "rho", "alpha", "beta"]].copy()
        v["weight"] = v["alpha"] / v["pi"] ** 2
        return v

    def plot(
        self,
        kind: Literal["beta_F", "visual_iv"] = "beta_F",
        *,
        ax=None,
        min_f: float = 0.0,
        label_top: int = 5,
    ):
        """Plot per-share estimates (needs matplotlib).

        ``"beta_F"``: each share's estimate against its first-stage F, marker
        area proportional to ``|alpha|``, filled for positive weights, with a
        dashed line at the Bartik estimate (GPSS's figure). Shares with
        ``F < min_f`` are left out. ``"visual_iv"``: reduced-form against
        first-stage coefficients with the ray of slope ``beta_bartik``.
        The ``label_top`` largest weights are labelled. Returns the axes.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("plotting needs matplotlib: pip install matplotlib") from exc
        if "F" not in self.table:
            raise ValueError("plots need per-share first stages (not available after by())")
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4.5))
        t = self.table
        top = set(self.top(label_top).index) if label_top else set()
        if kind == "beta_F":
            d = t[t["F"].notna() & t["beta"].notna() & (t["F"] >= min_f)]
            size = 400 * d["alpha"].abs() / max(d["alpha"].abs().max(), 1e-300)
            pos = d["alpha"] > 0
            ax.scatter(d.loc[pos, "F"], d.loc[pos, "beta"], s=size[pos], label="positive weight")
            ax.scatter(
                d.loc[~pos, "F"],
                d.loc[~pos, "beta"],
                s=size[~pos],
                facecolors="none",
                edgecolors="C1",
                label="negative weight",
            )
            ax.axhline(self.beta_bartik, ls="--", color="k", lw=1)
            ax.set_xlabel("First-stage F-statistic")
            ax.set_ylabel("Just-identified estimate $\\beta_k$")
            pts = d
            xcol, ycol = "F", "beta"
        elif kind == "visual_iv":
            pts = self.visual_iv()
            ax.scatter(pts["pi"], pts["rho"], s=12)
            lim = np.array([min(0.0, pts["pi"].min()), max(0.0, pts["pi"].max())])
            ax.plot(lim, self.beta_bartik * lim, ls="--", color="k", lw=1)
            ax.axhline(0, color="0.8", lw=0.8)
            ax.axvline(0, color="0.8", lw=0.8)
            ax.set_xlabel("First-stage coefficient $\\pi_k$")
            ax.set_ylabel("Reduced-form coefficient $\\rho_k$")
            xcol, ycol = "pi", "rho"
        else:
            raise ValueError("kind must be 'beta_F' or 'visual_iv'")
        for k in top:
            if k in pts.index:
                ax.annotate(
                    str(k),
                    (pts.at[k, xcol], pts.at[k, ycol]),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=8,
                    annotation_clip=False,
                )
        ax.margins(x=0.08)
        if kind == "beta_F":
            ax.legend(frameon=False, fontsize=8)
        return ax

    def summary(self) -> pd.Series:
        a = self.table["alpha"]
        b = self.table["beta"]
        ok = b.notna()
        top5 = self.top(5)
        out = {
            "beta_bartik": self.beta_bartik,
            "n_sectors": int(len(a)),
            "sum_positive_alpha": float(a[a > 0].sum()),
            "sum_negative_alpha": float(a[a < 0].sum()),
            "share_top5_abs_alpha": float(top5["alpha"].abs().sum() / a.abs().sum()),
            "corr_alpha_g": float(np.corrcoef(a, self.table["g"])[0, 1]) if len(a) > 1 else np.nan,
            "weighted_mean_beta_positive": float(
                (a[ok & (a > 0)] * b[ok & (a > 0)]).sum() / a[ok & (a > 0)].sum()
            )
            if (ok & (a > 0)).any()
            else np.nan,
            "weighted_mean_beta_negative": float(
                (a[ok & (a < 0)] * b[ok & (a < 0)]).sum() / a[ok & (a < 0)].sum()
            )
            if (ok & (a < 0)).any()
            else np.nan,
        }
        return pd.Series(out)


def _cluster_sum_rows(m: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = np.zeros((n_groups, m.shape[1]))
    np.add.at(out, codes, m)
    return out


def rotemberg(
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
    small_sample: Literal["stata", "none"] = "stata",
    demean_shocks: bool = False,
) -> RotembergResult:
    """Rotemberg weights of a Bartik instrument.

    With residualisation on the controls (weighted), the Bartik IV estimate
    equals ``sum_k alpha_k beta_k`` where

    * ``alpha_k = g_k s_k' x / sum_j g_j s_j' x`` (``s_k`` = shares of sector k,
      ``x`` = residualised endogenous regressor),
    * ``beta_k = s_k' y / s_k' x`` is the just-identified IV estimate using
      the shares of sector k alone as the instrument.

    For panels, give share columns per sector x period (shocks likewise), so
    that each column is one instrument; :meth:`RotembergResult.by` then sums
    the weights over periods.

    Parameters
    ----------
    formula:
        Alternative to ``y``, ``endog``, ``controls``, ``categorical`` and
        ``absorb``, in fixest/pyfixest syntax: ``"y ~ c1 | region | x ~ z"``. Terms are
        column names, ``C(var)`` or ``i(var)`` for categorical controls, ``0``
        or ``-1`` to drop the intercept; the optional fixed-effects part takes
        ``a + b`` and interactions ``a^b``. The formula may also come first and
        the data second, as in pyfixest.
        A named instrument column is checked against ``shares @ shocks``.
    region_cluster:
        Cluster variable for the per-share first-stage F-statistics (otherwise
        heteroskedasticity-robust).
    small_sample:
        Corrections for those F-statistics: ``"stata"`` (HC1, or
        ``G/(G-1) (n-1)/(n-p)`` with clusters, as Stata's ``regress``) or
        ``"none"``.
    demean_shocks:
        Subtract the (unweighted) mean shock before computing the weights.
        When the sum of shares is collinear with the controls (e.g. shares
        that sum to one, with an intercept), the weights depend on where the
        shocks are centred while the estimate does not; GPSS recommend
        reporting the weights for demeaned shocks in that case.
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
    if small_sample not in ("stata", "none"):
        raise ValueError("small_sample must be 'stata' or 'none'")
    sh = shares if isinstance(shares, pd.DataFrame) else pd.DataFrame(np.asarray(shares, float))
    g = align_shocks(sh, shocks)
    d = _design.build(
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
    notes: list[str] = []
    w = d.w
    part = d.part
    yd = part.resid(d.y)
    xd = part.resid(d.endog)
    a = d.shares
    sx = a.T @ (w * xd)  # s_k' W x
    sy = a.T @ (w * yd)

    total_share = a.sum(axis=1)
    tn = float(np.sqrt(np.sum(w * total_share**2)))
    collinear_sum = tn > 0 and float(np.sqrt(np.sum(w * part.resid(total_share) ** 2))) <= 1e-6 * tn
    if demean_shocks:
        g = g - g.mean()
        notes.append("weights computed with demeaned shocks (column g is demeaned)")
    elif collinear_sum:
        notes.append(
            "the sum of shares is collinear with the controls, so the weights depend on "
            "how the shocks are centred (the estimate does not); consider demean_shocks=True"
        )

    num = g * sx
    total = float(num.sum())
    if total == 0:
        raise ValueError("the Bartik instrument has no first stage (sum of g_k s_k'x is zero)")
    alpha = num / total
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_k = np.where(sx != 0, sy / sx, np.nan)
    beta_bartik = float((g * sy).sum() / total)

    # Per-share first stages and reduced forms, a block of columns at a time.
    n, k_all = a.shape
    p = d.k_controls(cluster=d.region_cluster is not None) + 1
    if d.region_cluster is not None:
        codes, uniq = pd.factorize(d.region_cluster)
        n_g = len(uniq)
        corr = n_g / (n_g - 1) * (n - 1) / (n - p) if small_sample == "stata" else 1.0
    else:
        codes, n_g = None, 0
        corr = n / (n - p) if small_sample == "stata" else 1.0
    pi = np.full(k_all, np.nan)
    rho = np.full(k_all, np.nan)
    f_stat = np.full(k_all, np.nan)
    for j0 in range(0, k_all, _CHUNK):
        j1 = min(j0 + _CHUNK, k_all)
        raw = a[:, j0:j1]
        st = part.resid(raw)
        ss = np.sum(w[:, None] * st * st, axis=0)
        scale = np.sum(w[:, None] * raw * raw, axis=0)
        good = ss > 1e-12 * np.maximum(scale, np.finfo(float).tiny)
        with np.errstate(divide="ignore", invalid="ignore"):
            pic = np.where(good, sx[j0:j1] / ss, np.nan)
            rhoc = np.where(good, sy[j0:j1] / ss, np.nan)
        u = xd[:, None] - st * np.nan_to_num(pic)[None, :]
        sc = w[:, None] * st * u
        if codes is not None:
            sc = _cluster_sum_rows(sc, codes, n_g)
        with np.errstate(divide="ignore", invalid="ignore"):
            var = np.sum(sc * sc, axis=0) / ss**2 * corr
            fc = np.where(good & (var > 0), pic**2 / var, np.nan)
        pi[j0:j1], rho[j0:j1], f_stat[j0:j1] = pic, rhoc, fc

    table = pd.DataFrame(
        {"g": g, "alpha": alpha, "beta": beta_k, "pi": pi, "rho": rho, "F": f_stat},
        index=sh.columns,
    )
    table.index.name = "sector"
    return RotembergResult(beta_bartik=beta_bartik, table=table, notes=notes)
