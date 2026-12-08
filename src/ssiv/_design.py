"""Assemble arrays from a DataFrame, a share matrix and options."""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from ._linalg import Absorber, Partial

ArrayLike = np.ndarray | pd.Series | pd.DataFrame | Sequence[float]


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def external_stacklevel() -> int:
    """``stacklevel`` that points a warning at the first caller outside ssiv.

    Call it from the function that issues the warning.
    """
    level = 1
    f = sys._getframe(1)
    while f is not None and os.path.dirname(os.path.abspath(f.f_code.co_filename)) == _PKG_DIR:
        f = f.f_back
        level += 1
    return level


class ShareDataWarning(UserWarning):
    """Suspicious share data: missing values, negative shares or rows summing above one."""


def check_share_data(sh: pd.DataFrame, usable: np.ndarray) -> None:
    """Warn about missing, negative or too-large shares among otherwise usable rows."""
    stacklevel = external_stacklevel()
    a = sh.to_numpy(float)
    miss = np.isnan(a).any(axis=1) & usable
    if miss.any():
        warnings.warn(
            f"{int(miss.sum())} row(s) have missing shares and are dropped; if a missing share "
            "means no exposure to that sector, fill it with 0 (shares.fillna(0))",
            ShareDataWarning,
            stacklevel=stacklevel,
        )
    ok = usable & ~np.isnan(a).any(axis=1)
    if not ok.any():
        return
    b = a[ok]
    if (b < 0).any():
        warnings.warn(
            f"{int((b < 0).sum())} negative share(s): exposure shares are normally "
            "non-negative fractions (e.g. of a region's employment)",
            ShareDataWarning,
            stacklevel=stacklevel,
        )
    top = float(b.sum(axis=1).max())
    if top > 1.01:
        warnings.warn(
            f"shares sum to more than one in some rows (largest sum {top:.4g}); shift-share "
            "shares are normally fractions of a total, so percentages or levels should be "
            "rescaled (ignore this for interacted shares such as a_l * s_lk)",
            ShareDataWarning,
            stacklevel=stacklevel,
        )


class IncompleteSharesWarning(UserWarning):
    """Shares do not sum to a constant and their sum is not among the controls.

    With incomplete shares, identification from exogenous shocks requires
    controlling for the sum of shares (Borusyak, Hull and Jaravel, 2022, 2025;
    Adão, Kolesár and Morales, 2019). Silence with
    ``warnings.filterwarnings("ignore", category=ssiv.IncompleteSharesWarning)``.
    """


def check_share_sum(shares: np.ndarray, part: Partial, w: np.ndarray, stacklevel: int = 3) -> bool:
    """Warn when the row sums of ``shares`` are not spanned by the controls.

    ``part`` residualises on the controls (and absorbed fixed effects). Returns
    True when a warning was issued.
    """
    total = shares.sum(axis=1)
    norm = float(np.sqrt(np.sum(w * total**2)))
    if norm == 0:
        return False
    r = part.resid(total)
    if float(np.sqrt(np.sum(w * r**2))) <= 1e-6 * norm:
        return False
    stacklevel = external_stacklevel()
    warnings.warn(
        "the shares do not sum to a constant and their sum is not among the controls. "
        "With incomplete shares, control for the sum of shares (ssiv.share_sum; in panels, "
        "interacted with period indicators via share_sum(shares, by=period)) unless the "
        "design rests on exogenous shares.",
        IncompleteSharesWarning,
        stacklevel=stacklevel,
    )
    return True


@dataclass
class Design:
    """Arrays used by the estimators, after dropping incomplete rows."""

    y: np.ndarray
    x: np.ndarray | None  # shift-share variable (regressor or instrument)
    endog: np.ndarray | None  # endogenous regressor (IV only)
    z: np.ndarray  # controls (incl. intercept)
    w: np.ndarray  # regression weights
    shares: np.ndarray  # n x S
    sector_names: list
    control_names: list[str]
    region_cluster: np.ndarray | None
    sector_cluster: np.ndarray  # length S
    n_dropped: int
    rows: np.ndarray  # boolean mask of the rows of data that were used
    fe: Absorber | None = None  # absorbed fixed effects (z is then demeaned)
    dropped_controls: list[str] = field(default_factory=list)

    @cached_property
    def part(self) -> Partial:
        """Residualiser on the fixed effects and the controls."""
        return Partial(self.z, self.w, self.fe)

    def k_controls(self, cluster: bool = False) -> int:
        """Parameters used by the controls and fixed effects (for small-sample corrections).

        With ``cluster=True``, fixed effects nested in the region clusters are not
        counted (as in fixest and reghdfe).
        """
        k = self.part.rank
        if self.fe is not None:
            k += self.fe.df - (self.fe.df_nested if cluster else 0)
        return k

    @property
    def n(self) -> int:
        return self.y.size


def _column(data: pd.DataFrame, spec, name: str) -> pd.Series:
    if spec is None:
        raise ValueError(f"{name} is required")
    if isinstance(spec, str):
        if spec not in data.columns:
            raise KeyError(f"column '{spec}' ({name}) not found in data")
        return data[spec]
    arr = np.asarray(spec)
    if arr.ndim != 1 or arr.shape[0] != len(data):
        raise ValueError(f"{name} must have one value per row of data")
    return pd.Series(arr, index=data.index)


def _shares_frame(shares, data: pd.DataFrame) -> pd.DataFrame:
    if isinstance(shares, pd.DataFrame):
        if shares.shape[0] != len(data):
            raise ValueError(
                f"shares must have one row per row of data ({len(data)} rows, "
                f"shares have {shares.shape[0]}); for shares in long format use "
                "ssiv.shares_from_long(..., data=data)"
            )
        if shares.columns.has_duplicates:
            dup = shares.columns[shares.columns.duplicated()].unique().tolist()
            raise ValueError(f"share columns must have unique sector labels; duplicated: {dup[:3]}")
        if not shares.index.equals(data.index):
            if set(shares.index) == set(data.index):
                shares = shares.loc[data.index]
            else:
                shares = shares.set_axis(data.index, axis=0)
        return shares.astype(float)
    arr = np.asarray(shares, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != len(data):
        raise ValueError("shares must be a 2-D array with one row per row of data")
    return pd.DataFrame(arr, index=data.index)


def _is_categorical(col: pd.Series) -> bool:
    """Text and category columns become dummies; numbers and booleans enter as values."""
    return not (pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col))


def controls_matrix(
    data: pd.DataFrame,
    controls: Sequence[str] | None,
    categorical: Sequence[str] | None,
    intercept: bool,
    drop_first: bool | None = None,
) -> pd.DataFrame:
    """Numeric control matrix: intercept, numeric controls and dummies of categoricals.

    Boolean columns become 0/1. Text and category columns, and any column listed
    in ``categorical``, become dummies with the first level dropped (unless there
    is neither an intercept nor absorbed fixed effects).
    """
    controls = list(controls or [])
    categorical = list(categorical or [])
    drop = intercept if drop_first is None else drop_first
    parts = []
    if intercept:
        parts.append(pd.Series(1.0, index=data.index, name="(Intercept)"))
    for c in controls:
        if c not in data.columns:
            raise KeyError(f"control '{c}' not found in data")
        col = data[c]
        if c in categorical or _is_categorical(col):
            parts.append(
                pd.get_dummies(col, prefix=c, drop_first=drop, dummy_na=False).astype(float)
            )
        else:
            parts.append(col.astype(float).rename(c))
    for c in categorical:
        if c not in controls:
            if c not in data.columns:
                raise KeyError(f"categorical '{c}' not found in data")
            parts.append(pd.get_dummies(data[c], prefix=c, drop_first=drop).astype(float))
    if not parts:
        return pd.DataFrame(index=data.index)
    return pd.concat(parts, axis=1)


def build(
    data: pd.DataFrame,
    *,
    y,
    shares,
    x=None,
    endog=None,
    controls: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    intercept: bool = True,
    weights=None,
    region_cluster=None,
    sector_cluster: ArrayLike | None = None,
    absorb=None,
    check_shares: bool = True,
) -> Design:
    """Collect and align all inputs; drop rows with missing values.

    ``absorb``: column name(s) of fixed effects to absorb. The intercept is then
    absorbed too, and the controls are stored demeaned.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    sh = _shares_frame(shares, data)
    cols = {"y": _column(data, y, "y")}
    if x is not None:
        cols["x"] = _column(data, x, "x")
    if endog is not None:
        cols["endog"] = _column(data, endog, "endog")
    cols["w"] = (
        pd.Series(1.0, index=data.index) if weights is None else _column(data, weights, "weights")
    )
    if region_cluster is not None:
        cols["region_cluster"] = _column(data, region_cluster, "region_cluster")
    fe_cols = [] if absorb is None else ([absorb] if isinstance(absorb, str) else list(absorb))
    fe_series = [_column(data, a, f"absorb[{j}]") for j, a in enumerate(fe_cols)]
    if fe_cols:
        zdf = controls_matrix(data, controls, categorical, intercept=False, drop_first=True)
    else:
        zdf = controls_matrix(data, controls, categorical, intercept)

    frame = pd.DataFrame({k: v.to_numpy() for k, v in cols.items()}, index=data.index)
    numeric = [k for k in frame.columns if k != "region_cluster"]
    ok = frame[numeric].notna().all(axis=1).to_numpy().copy()  # writable under copy-on-write
    ok &= zdf.notna().all(axis=1).to_numpy()
    if check_shares:
        check_share_data(sh, ok.copy())
    ok &= sh.notna().all(axis=1).to_numpy()
    if "region_cluster" in frame:
        ok &= frame["region_cluster"].notna().to_numpy()
    for f in fe_series:
        ok &= f.notna().to_numpy()
    w = frame["w"].to_numpy(dtype=float)
    if np.any(w[ok] < 0):
        raise ValueError("weights must be non-negative")
    ok &= w > 0

    s_count = sh.shape[1]
    if sector_cluster is None:
        sc = np.arange(s_count)
    else:
        sc = np.asarray(sector_cluster)
        if sc.shape[0] != s_count:
            raise ValueError("sector_cluster must have one entry per column of shares")

    get = lambda k: frame.loc[ok, k].to_numpy(dtype=float) if k in frame else None  # noqa: E731
    rc = frame.loc[ok, "region_cluster"].to_numpy() if "region_cluster" in frame else None
    z = zdf.loc[ok].to_numpy(dtype=float)
    znames = list(zdf.columns)
    fe = None
    dropped: list[str] = []
    if fe_series:
        fe = Absorber([f.to_numpy()[ok] for f in fe_series], w[ok], cluster=rc)
        zd = fe.demean(z)
        sw = np.sqrt(w[ok])[:, None]
        keep = np.linalg.norm(zd * sw, axis=0) > 1e-7 * np.linalg.norm(z * sw, axis=0)
        dropped = [c for c, k in zip(znames, keep, strict=True) if not k]
        z, znames = zd[:, keep], [c for c, k in zip(znames, keep, strict=True) if k]
        if not fe.converged:
            warnings.warn(
                "demeaning by the fixed effects did not converge; results may be inaccurate",
                stacklevel=3,
            )
    return Design(
        y=get("y"),
        x=get("x"),
        endog=get("endog"),
        z=z,
        w=w[ok],
        shares=sh.loc[ok].to_numpy(dtype=float),
        sector_names=list(sh.columns),
        control_names=znames,
        region_cluster=rc,
        sector_cluster=sc,
        n_dropped=int((~ok).sum()),
        rows=ok,
        fe=fe,
        dropped_controls=dropped,
    )
