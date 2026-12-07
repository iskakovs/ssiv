import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import ssiv
from ssiv._linalg import wls_residuals
from ssiv.diagnostics import _weighted_quantile


def test_shock_summary_weights_and_effective_number(sim):
    data, sh, g, cl = sim
    s = ssiv.shock_summary(sh, g, weights=data["w"], sector_cluster=cl)
    e = data["w"].to_numpy()
    s_n = sh.to_numpy().T @ e / e.sum()
    w = s_n / s_n.sum()
    t = s.table
    assert np.allclose(t["s_n"], s_n)
    assert np.isclose(t["weight"].sum(), 1.0)
    assert np.isclose(s.stats["effective_n_shocks"], 1 / np.sum(w**2))
    assert np.isclose(s.stats["largest_weight"], w.max())
    assert np.isclose(s.stats["mean"], np.sum(w * g.to_numpy()))
    k = len(g)
    sd = np.sqrt(k / (k - 1) * np.sum(w * (g.to_numpy() - np.sum(w * g.to_numpy())) ** 2))
    assert np.isclose(s.stats["sd"], sd)
    wc = pd.Series(w).groupby(cl).sum()
    assert s.stats["n_clusters"] == len(wc)
    assert np.isclose(s.stats["effective_n_clusters"], 1 / np.sum(wc**2))
    # same importance weights as the shock-level IV reports
    r = ssiv.shock_level_iv(data, y="y", endog="x", shares=sh, shocks=g, weights="w")
    assert np.isclose(r.effective_n_shocks, s.stats["effective_n_shocks"])
    assert "effective_n_shocks" in repr(s)


def test_shock_summary_equal_exposure_gives_k_effective_shocks():
    sh = pd.DataFrame(np.full((5, 4), 0.25), columns=list("abcd"))
    s = ssiv.shock_summary(sh, pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd")))
    assert np.isclose(s.stats["effective_n_shocks"], 4.0)
    assert np.isclose(s.stats["mean"], 2.5)
    assert np.isclose(s.stats["median"], 2.5)  # cumulative weight hits 0.5 exactly


def test_weighted_quantile_follows_stata_rule():
    x = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.array([0.1, 0.4, 0.2, 0.3])
    # sorted: 1 (0.4), 2 (0.6), 3 (0.7), 4 (1.0)
    assert _weighted_quantile(x, w, 0.25) == 1.0
    assert _weighted_quantile(x, w, 0.5) == 2.0
    assert _weighted_quantile(x, w, 0.6) == 2.5  # exactly on a boundary: average
    assert _weighted_quantile(x, w, 0.75) == 4.0


def test_shock_summary_residualised_on_controls(sim):
    data, sh, g, cl = sim
    q = pd.DataFrame({"grp": cl % 2}, index=sh.columns)
    s = ssiv.shock_summary(sh, g, shock_controls=q)
    assert abs(s.stats["mean_resid"]) < 1e-12
    s_n = s.table["s_n"].to_numpy()
    z = np.column_stack([np.ones(len(g)), q.to_numpy()])
    assert np.allclose(s.table["g_resid"], wls_residuals(g.to_numpy(), z, s_n))


def test_shock_summary_drops_unexposed_sectors_and_errors():
    sh = pd.DataFrame({"a": [0.5, 0.2], "b": [0.0, 0.0], "c": [0.5, 0.8]})
    s = ssiv.shock_summary(sh, [1.0, 9.0, 2.0])
    assert list(s.table.index) == ["a", "c"]
    with pytest.raises(ValueError, match="positive exposure"):
        ssiv.shock_summary(sh * 0, [1.0, 9.0, 2.0])
    with pytest.raises(ValueError, match="sector_cluster"):
        ssiv.shock_summary(sh, [1.0, 9.0, 2.0], sector_cluster=[1, 2])
    with pytest.raises(ValueError, match="weights"):
        ssiv.shock_summary(sh, [1.0, 9.0, 2.0], weights=[1.0])


def test_balance_shocks_regression(sim):
    data, sh, g, cl = sim
    rng = np.random.default_rng(1)
    cov = pd.DataFrame(
        {"exact": 2.0 - 3.0 * g.to_numpy(), "noise": rng.normal(size=len(g))}, index=sh.columns
    )
    b = ssiv.balance_shocks(sh, g, cov)
    assert np.isclose(b.loc["exact", "coef"], -3.0)
    assert b.loc["exact", "se"] < 1e-10
    # noise: weighted least squares slope with robust SE
    s_n = sh.to_numpy().mean(axis=0)
    z = np.ones((len(g), 1))
    gt = wls_residuals(g.to_numpy(), z, s_n)
    ct = wls_residuals(cov["noise"].to_numpy(), z, s_n)
    coef = np.sum(s_n * gt * ct) / np.sum(s_n * gt**2)
    u = ct - coef * gt
    se = np.sqrt(np.sum((s_n * gt * u) ** 2)) / np.sum(s_n * gt**2)
    assert np.isclose(b.loc["noise", "coef"], coef)
    assert np.isclose(b.loc["noise", "se"], se)
    # singleton clusters equal no clustering; covariates as an array work too
    b2 = ssiv.balance_shocks(sh, g, cov.to_numpy(), sector_cluster=np.arange(len(g)))
    assert np.allclose(b2["coef"].to_numpy(), b["coef"].to_numpy())
    assert np.allclose(b2["se"].to_numpy(), b["se"].to_numpy())


def test_balance_shocks_missing_values_and_controls(sim):
    data, sh, g, cl = sim
    cov = pd.Series(np.arange(len(g), dtype=float), index=sh.columns, name="trend")
    cov.iloc[:3] = np.nan
    q = pd.Series(cl.astype(float), index=sh.columns)
    b = ssiv.balance_shocks(sh, g, cov, shock_controls=q, sector_cluster=cl)
    assert b.loc["trend", "n_shocks"] == len(g) - 3
    with pytest.raises(KeyError):
        ssiv.balance_shocks(sh, g, cov.iloc[1:].set_axis(sh.columns[1:]))


def test_balance_units_equals_ols_with_shock_level_se(sim):
    data, sh, g, cl = sim
    data = data.assign(ss=ssiv.share_sum(sh), lag=np.random.default_rng(3).normal(size=len(data)))
    b = ssiv.balance_units(
        data, ["lag", "c1"], shares=sh, shocks=g, controls=["ss"], weights="w", sector_cluster=cl
    )
    z = sh.to_numpy() @ g.to_numpy()
    zc = np.column_stack([np.ones(len(data)), data["ss"]])
    w = data["w"].to_numpy()
    zt = wls_residuals(z, zc, w)
    lt = wls_residuals(data["lag"].to_numpy(), zc, w)
    assert np.isclose(b.loc["lag", "coef"], np.sum(w * zt * lt) / np.sum(w * zt * zt))
    r = ssiv.shock_level_iv(
        data, y="lag", endog=z, shares=sh, shocks=g, controls=["ss"], weights="w", sector_cluster=cl
    )
    assert np.isclose(b.loc["lag", "se"], r.se)
    assert b.loc["lag", "n_obs"] == len(data) == r.n_obs
    data.loc[:4, "ss"] = np.nan  # rows missing a control are dropped and counted
    b2 = ssiv.balance_units(data, ["lag"], shares=sh, shocks=g, controls=["ss"])
    assert b2.loc["lag", "n_obs"] == len(data) - 5


def test_balance_units_warns_once_without_share_sum(sim):
    data, sh, g, cl = sim
    with pytest.warns(ssiv.IncompleteSharesWarning) as rec:
        ssiv.balance_units(data, ["c1", "y"], shares=sh, shocks=g)
    assert len(rec) == 1
    assert rec[0].filename == __file__


def test_heterogeneity_weights():
    sh = pd.DataFrame({"a": [1.0, 0.5], "b": [0.0, 0.5]}, index=["r1", "r2"])
    hw = ssiv.heterogeneity_weights(sh)
    # e_l s_lk^2: r1 -> 1, r2 -> 0.25 + 0.25
    assert np.allclose(hw.units, [1 / 1.5, 0.5 / 1.5])
    assert np.allclose(hw.shocks, [1.25 / 1.5, 0.25 / 1.5])
    hw2 = ssiv.heterogeneity_weights(sh, shock_variance=[1.0, 3.0], weights=[2.0, 1.0])
    m = np.array([[2.0, 0.0], [0.25, 0.75]])
    assert np.allclose(hw2.units, m.sum(1) / m.sum())
    assert np.allclose(hw2.shocks, m.sum(0) / m.sum())
    with pytest.raises(ValueError):
        ssiv.heterogeneity_weights(sh, shock_variance=[-1.0, 1.0])


def test_incomplete_shares_warning_logic(sim):
    data, sh, g, cl = sim
    data = data.assign(ss=ssiv.share_sum(sh))
    with pytest.warns(ssiv.IncompleteSharesWarning) as rec:
        ssiv.reg_ss(data, y="y", x="z", shares=sh, method="ehw")
    assert rec[0].filename == __file__
    with pytest.warns(ssiv.IncompleteSharesWarning):
        ssiv.ivreg_ss(data, y="y", endog="x", instrument="z", shares=sh, method="ehw")
    with pytest.warns(ssiv.IncompleteSharesWarning) as rec:
        ssiv.shock_level_iv(data, y="y", endog="x", shares=sh, shocks=g)
    assert rec[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", ssiv.IncompleteSharesWarning)
        ssiv.reg_ss(data, y="y", x="z", shares=sh, controls=["ss"], method="ehw")
        ssiv.shock_level_iv(data, y="y", endog="x", shares=sh, shocks=g, controls=["ss"])
        ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g)  # share-based: no warning
        dc, shc, gc, _ = simulate(complete=True)
        ssiv.reg_ss(dc, y="y", x="z", shares=shc, method="ehw")  # constant sum, intercept
    with pytest.warns(ssiv.IncompleteSharesWarning):
        ssiv.reg_ss(dc, y="y", x="z", shares=shc, intercept=False, method="ehw")


def test_share_sum_by_period(sim):
    data, sh, g, cl = sim
    period = np.where(np.arange(len(sh)) % 2 == 0, 1990, 2000)
    ss = ssiv.share_sum(sh, by=period)
    assert list(ss.columns) == ["share_sum_1990", "share_sum_2000"]
    assert np.allclose(ss.sum(axis=1), ssiv.share_sum(sh))
    assert np.all(ss.loc[period == 1990, "share_sum_2000"] == 0)
    with pytest.raises(ValueError):
        ssiv.share_sum(sh, by=period[:-1])
