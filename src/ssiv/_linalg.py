"""Weighted least-squares helpers and collinearity detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


def wls_residuals(a: np.ndarray, z: np.ndarray | None, w: np.ndarray) -> np.ndarray:
    """Residuals of a weighted least-squares regression of ``a`` on ``z``.

    ``a`` may be a vector or a matrix (each column is residualised).
    Rank-deficient ``z`` is handled through a minimum-norm solution, which
    leaves the residuals unchanged.
    """
    if z is None or z.shape[1] == 0:
        return np.array(a, dtype=float, copy=True)
    sw = np.sqrt(w)
    a2 = a if a.ndim == 2 else a[:, None]
    coef = np.linalg.lstsq(z * sw[:, None], a2 * sw[:, None], rcond=None)[0]
    r = a2 - z @ coef
    return r if a.ndim == 2 else r[:, 0]


def wls_coef(a: np.ndarray, z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares coefficients of ``a`` on ``z``."""
    sw = np.sqrt(w)
    return np.linalg.lstsq(z * sw[:, None], a * sw, rcond=None)[0]


def matrix_rank(z: np.ndarray | None) -> int:
    if z is None or z.shape[1] == 0:
        return 0
    return int(np.linalg.matrix_rank(z))


def independent_columns(a: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Boolean mask of columns kept when dropping collinear columns in order.

    A column is dropped when the norm of its projection off the span of the
    columns kept before it is at most ``tol`` times its own norm. This mirrors
    the column-dropping rule of R's ``lm`` (earlier columns are kept), so the
    same sectors are dropped when a share matrix is collinear.
    """
    n, k = a.shape
    norms = np.linalg.norm(a, axis=0)
    keep = norms > 0
    if not keep.any():
        return keep
    # Fast path: a column's residual off the other columns is at least the smallest
    # singular value, so if that exceeds tol times the largest column norm, no column
    # can be dropped by the rule below.
    if keep.sum() <= n:
        s_min = np.linalg.svd(a[:, keep], compute_uv=False)[-1]
        if s_min > tol * norms[keep].max():
            return keep
    basis = np.zeros((n, 0))
    for j in range(k):
        if not keep[j]:
            continue
        v = a[:, j].astype(float)
        for _ in range(2):  # re-orthogonalise for numerical stability
            v = v - basis @ (basis.T @ v)
        nv = np.linalg.norm(v)
        if nv <= tol * norms[j]:
            keep[j] = False
        else:
            basis = np.column_stack([basis, v / nv])
    return keep


class Partial:
    """Weighted partialling-out of a fixed set of controls.

    Builds an orthonormal basis of ``sqrt(w) * z`` once, so that many columns
    (e.g. every share column) can be residualised cheaply. ``resid`` returns
    residuals in the original (unweighted) scale, like :func:`wls_residuals`.
    With ``fe``, columns are first demeaned by the fixed effects, and ``z``
    must already be demeaned (Frisch-Waugh-Lovell).
    """

    def __init__(self, z: np.ndarray | None, w: np.ndarray, fe: Absorber | None = None):
        self.fe = fe
        self.sw = np.sqrt(w)
        if z is None or z.shape[1] == 0:
            self.q = np.zeros((len(w), 0))
            self.rank = 0
            return
        u, s, _ = np.linalg.svd(z * self.sw[:, None], full_matrices=False)
        tol = s.max() * max(z.shape) * np.finfo(float).eps if s.size else 0.0
        self.q = u[:, s > tol]
        self.rank = int(self.q.shape[1])

    def resid(self, a: np.ndarray) -> np.ndarray:
        if self.fe is not None:
            a = self.fe.demean(a)
        a2 = a if a.ndim == 2 else a[:, None]
        t = a2 * self.sw[:, None]
        r = (t - self.q @ (self.q.T @ t)) / np.where(self.sw > 0, self.sw, 1.0)[:, None]
        return r if a.ndim == 2 else r[:, 0]


class Absorber:
    """Weighted demeaning by one or more sets of fixed effects.

    Uses the method of alternating projections: subtract weighted group means
    for each set of fixed effects in turn until the result stops changing.
    One set of fixed effects needs a single pass. Also counts the degrees of
    freedom the fixed effects use (exact for one or two sets; for more, the
    number of levels minus one per extra set).
    """

    def __init__(
        self,
        codes: list[np.ndarray],
        w: np.ndarray,
        cluster: np.ndarray | None = None,
        tol: float = 1e-10,
        maxiter: int = 10_000,
    ):
        self.w = w
        self.tol = tol
        self.maxiter = maxiter
        self.groups = []
        levels = []
        for c in codes:
            dense, uniq = pd.factorize(c, sort=False)
            order = np.argsort(dense, kind="stable")
            starts = np.flatnonzero(np.r_[True, np.diff(dense[order]) != 0])
            wsum = np.add.reduceat(w[order], starts)
            self.groups.append((dense, order, starts, wsum))
            levels.append(len(uniq))
        self.levels = levels
        if len(codes) == 1:
            self.df = levels[0]
        elif len(codes) == 2:
            self.df = levels[0] + levels[1] - _n_components(self.groups[0][0], self.groups[1][0])
        else:
            self.df = sum(levels) - (len(codes) - 1)
        # Degrees of freedom of fixed effects nested in the clusters (not counted
        # in cluster-robust small-sample corrections, as in fixest and reghdfe).
        self.df_nested = 0
        if cluster is not None:
            cl, _ = pd.factorize(cluster)
            nested = [bool((pd.Series(cl).groupby(g[0]).nunique() == 1).all()) for g in self.groups]
            self.df_nested = min(
                self.df, sum(lv for lv, ok in zip(levels, nested, strict=True) if ok)
            )
        self.converged = True

    def _sweep(self, x: np.ndarray, g) -> None:
        dense, order, starts, wsum = g
        sums = np.add.reduceat((x * self.w[:, None])[order], starts, axis=0)
        x -= (sums / wsum[:, None])[dense]

    def demean(self, a: np.ndarray) -> np.ndarray:
        x = np.array(a, dtype=float, copy=True)
        one_d = x.ndim == 1
        if one_d:
            x = x[:, None]
        if x.shape[1] == 0:
            return x[:, 0] if one_d else x
        if len(self.groups) == 1:
            self._sweep(x, self.groups[0])
        else:
            scale = max(float(np.max(np.abs(x))), 1.0)
            for _ in range(self.maxiter):
                before = x.copy()
                for g in self.groups:
                    self._sweep(x, g)
                if float(np.max(np.abs(x - before))) <= self.tol * scale:
                    break
            else:
                self.converged = False
        return x[:, 0] if one_d else x


def _n_components(a: np.ndarray, b: np.ndarray) -> int:
    """Connected components of the bipartite graph linking levels of two fixed effects."""
    na = int(a.max()) + 1
    edges = np.unique(np.column_stack([a, b + na]), axis=0)
    parent = list(range(na + int(b.max()) + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for u, v in edges:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv
    return len({find(i) for i in range(len(parent))})
