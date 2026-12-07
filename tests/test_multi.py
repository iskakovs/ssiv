import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import ssiv
from ssiv._linalg import wls_residuals


@pytest.mark.parametrize(
    "opts",
    [
        dict(),
        dict(shock_constant=True),
        dict(sector_cluster=True),
        dict(weights="w", shock_constant=True, sector_cluster=True),
        dict(shock_controls=True, shock_constant=True),
    ],
)
def test_one_instrument_equals_shock_level_iv(sim, opts):
    data, sh, g, cl = sim
    q = pd.Series(np.random.default_rng(0).normal(size=len(g)), index=sh.columns)
    data = data.assign(ss=ssiv.share_sum(sh), aq=ssiv.share_aggregate(sh, q).iloc[:, 0])
    sc = opts.get("shock_constant", False)
    qq = q if opts.get("shock_controls") else None
    clus = cl if opts.get("sector_cluster") else None
    ctr = ["c1", "ss", "aq"]
    a = ssiv.shock_level_iv(
        data,
        y="y",
        endog="x",
        shares=sh,
        shocks=g,
        controls=ctr,
        weights=opts.get("weights"),
        shock_controls=qq,
        shock_constant=sc,
        sector_cluster=clus,
    )
    b = ssiv.multi_shock_iv(
        data,
        y="y",
        endog=["x"],
        instruments=[ssiv.ShiftShare(sh, g, shock_controls=qq, shock_constant=sc)],
        controls=ctr,
        weights=opts.get("weights"),
        sector_cluster=clus,
    )
    assert np.isclose(a.beta, b.beta["x"])
    assert np.isclose(a.se, b.se["x"])
    assert np.isclose(a.effective_n_shocks, b.effective_n_shocks["x"])


def _location_iv(data, endog, instruments, controls, w=None):
    z = np.column_stack([np.ones(len(data))] + [data[c] for c in controls])
    w = np.ones(len(data)) if w is None else w
    x = wls_residuals(data[endog].to_numpy(), z, w)
    y = wls_residuals(data["y"].to_numpy(), z, w)
    zi = wls_residuals(np.column_stack(instruments), z, w)
    return np.linalg.solve(zi.T @ (w[:, None] * x), zi.T @ (w * y))


def test_interaction_terms_match_location_level_iv(sim):
    data, sh, g, cl = sim
    a = np.random.default_rng(1).uniform(0, 2, len(data))
    sha = sh.mul(a, axis=0)  # a_l z_l is a shift-share with shares a_l s_lk
    data = data.assign(a=a, xa=data["x"] * a, ss=ssiv.share_sum(sh), ssa=ssiv.share_sum(sha))
    ctr = ["c1", "a", "ss", "ssa"]
    m = ssiv.multi_shock_iv(
        data,
        y="y",
        endog=["x", "xa"],
        instruments=[(sh, g), {"shares": sha, "shocks": g}],
        controls=ctr,
        weights="w",
        sector_cluster=cl,
    )
    z1 = sh.to_numpy() @ g.to_numpy()
    b = _location_iv(data, ["x", "xa"], [z1, a * z1], ctr, w=data["w"].to_numpy())
    assert np.allclose(m.beta.to_numpy(), b)
    assert m.cov.shape == (2, 2) and np.allclose(m.cov, m.cov.T)
    assert np.allclose(np.sqrt(np.diag(m.cov)), m.se)
    assert "Appendix B.1" in repr(m)


def test_same_shares_equals_shock_level_iv_with_several_instruments(sim):
    data, sh, g, cl = sim
    rng = np.random.default_rng(2)
    g2 = pd.Series(rng.normal(size=len(g)), index=sh.columns)
    data = data.assign(x2=data["x"] * 0.3 + sh.to_numpy() @ g2.to_numpy() + rng.normal(size=400))
    data = data.assign(ss=ssiv.share_sum(sh))
    m = ssiv.multi_shock_iv(
        data,
        y="y",
        endog=["x", "x2"],
        instruments=[(sh, g), (sh, g2)],
        controls=["c1", "ss"],
        sector_cluster=cl,
    )
    # direct shock-level IV: aggregates on shocks, weighted by s_n (BHJ 2022)
    agg = ssiv.aggregate(data, shares=sh, variables=["y", "x", "x2"], controls=["c1", "ss"])
    s = agg["s_n"].to_numpy()
    gm = np.column_stack([g, g2])[sh.columns.get_indexer(agg.index)]
    xb = agg[["x", "x2"]].to_numpy()
    yb = agg["y"].to_numpy()
    om = gm.T @ (s[:, None] * xb)
    beta = np.linalg.solve(om, gm.T @ (s * yb))
    e = yb - xb @ beta
    sc = pd.DataFrame(s[:, None] * gm * e[:, None]).groupby(cl).sum().to_numpy()
    oi = np.linalg.inv(om)
    cov = oi @ sc.T @ sc @ oi.T
    assert np.allclose(m.beta.to_numpy(), beta)
    assert np.allclose(m.cov.to_numpy(), cov)


def test_different_shares_point_estimate_and_zero_exposure():
    data, sh, g, cl = simulate(n=300, s=30, seed=11)
    rng = np.random.default_rng(3)
    raw = rng.gamma(0.4, size=sh.shape)
    raw[:, :5] = 0.0  # sectors 0-4 have no exposure in the second instrument
    sh2 = pd.DataFrame(raw / raw.sum(1, keepdims=True), columns=sh.columns)
    g2 = pd.Series(rng.normal(size=30), index=sh.columns)
    data = data.assign(
        x2=sh2.to_numpy() @ g2.to_numpy() + rng.normal(size=300), ss=ssiv.share_sum(sh)
    )
    m = ssiv.multi_shock_iv(
        data,
        y="y",
        endog=["x", "x2"],
        instruments=[(sh, g), (sh2.to_numpy(), g2.to_numpy())],
        controls=["c1", "ss"],
    )
    b = _location_iv(
        data, ["x", "x2"], [sh.to_numpy() @ g.to_numpy(), sh2.to_numpy() @ g2.to_numpy()],
        ["c1", "ss"],
    )  # fmt: skip
    assert np.allclose(m.beta.to_numpy(), b)
    assert m.effective_n_shocks.index.tolist() == ["x", "x2"]
    assert m.n_shocks == 30


def test_beta0_and_errors(sim):
    data, sh, g, cl = sim
    data = data.assign(ss=ssiv.share_sum(sh))
    m = ssiv.multi_shock_iv(
        data, y="y", endog=["x"], instruments=[(sh, g)], controls=["ss"], beta0=[-0.5]
    )
    assert np.isclose(m.table["p"].iloc[0], 2 * (1 - __import__("statistics").NormalDist().cdf(
        abs((m.beta.iloc[0] + 0.5) / m.se.iloc[0]))))  # fmt: skip
    with pytest.raises(ValueError, match="one instrument per"):
        ssiv.multi_shock_iv(data, y="y", endog=["x", "z"], instruments=[(sh, g)])
    with pytest.raises(ValueError, match="same sectors"):
        ssiv.multi_shock_iv(
            data,
            y="y",
            endog=["x", "z"],
            instruments=[(sh, g), (sh.iloc[:, :-1], g.iloc[:-1])],
        )
    with pytest.raises(ValueError, match="singular"):
        ssiv.multi_shock_iv(
            data, y="y", endog=["x", "z"], instruments=[(sh, g), (sh, g)], controls=["ss"]
        )
    with pytest.raises(TypeError):
        ssiv.multi_shock_iv(data, y="y", endog=["x"], instruments=[sh])


def test_coverage_with_correlated_errors():
    """Exposure-robust intervals cover when errors are correlated through shares."""
    rng0 = np.random.default_rng(0)
    n, k, reps = 300, 60, 200
    a = rng0.gamma(0.3, size=(n, k))
    a /= a.sum(1, keepdims=True)
    b = rng0.gamma(0.3, size=(n, k))
    b /= b.sum(1, keepdims=True)
    truth = np.array([1.0, -0.5])
    hits = np.zeros(2)
    for r in range(reps):
        rng = np.random.default_rng(100 + r)
        g1, g2, nu = rng.normal(size=k), rng.normal(size=k), rng.normal(size=k)
        u = rng.normal(size=n)
        x1 = a @ g1 + 0.5 * u + rng.normal(size=n)
        x2 = b @ g2 + 0.5 * u + rng.normal(size=n)
        y = x1 * truth[0] + x2 * truth[1] + 2 * (a + b) @ nu + u + rng.normal(size=n)
        d = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
        m = ssiv.multi_shock_iv(d, y="y", endog=["x1", "x2"], instruments=[(a, g1), (b, g2)])
        hits += (m.table["ci_low"].to_numpy() <= truth) & (truth <= m.table["ci_high"].to_numpy())
    cover = hits / reps
    assert np.all(cover > 0.9) and np.all(cover < 0.995)
