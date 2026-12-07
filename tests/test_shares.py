import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import ssiv
from ssiv._linalg import wls_residuals


@pytest.fixture
def strong():
    # few sectors and a strong first stage, so per-share estimates are informative
    return simulate(n=500, s=8, seed=4, pi=2.0)


def test_rotemberg_per_share_first_stage_matches_regressions(strong):
    data, sh, g, cl = strong
    data = data.assign(**{c: sh[c] for c in sh.columns})
    r = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"], weights="w")
    t = r.table
    assert np.allclose(t["beta"], t["rho"] / t["pi"])
    for k in ["ind00", "ind05"]:
        fs = ssiv.reg_ss(data, y="x", x=k, shares=sh, controls=["c1"], weights="w", method="ehw")
        rf = ssiv.reg_ss(data, y="y", x=k, shares=sh, controls=["c1"], weights="w", method="ehw")
        assert np.isclose(t.loc[k, "pi"], fs.beta)
        assert np.isclose(t.loc[k, "rho"], rf.beta)
        assert np.isclose(t.loc[k, "F"], (fs.beta / fs.se["ehw"]) ** 2)
    rc = ssiv.rotemberg(
        data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"], region_cluster="state"
    )
    fs = ssiv.reg_ss(
        data,
        y="x",
        x="ind03",
        shares=sh,
        controls=["c1"],
        region_cluster="state",
        method="region_cluster",
    )
    assert np.isclose(rc.table.loc["ind03", "F"], (fs.beta / fs.se["region_cluster"]) ** 2)
    rn = ssiv.rotemberg(
        data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"], small_sample="none"
    )
    n, p = len(data), 3
    stata = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"])
    assert np.allclose(rn.table["F"] * (n - p) / n, stata.table["F"])


def test_visual_iv_slope_is_the_bartik_estimate(strong):
    data, sh, g, cl = strong
    r = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"])
    v = r.visual_iv()
    slope = np.sum(v["weight"] * v["rho"] * v["pi"]) / np.sum(v["weight"] * v["pi"] ** 2)
    assert np.isclose(slope, r.beta_bartik)
    iv = ssiv.ivreg_ss(
        data, y="y", endog="x", instrument="z", shares=sh, controls=["c1"], method="ehw"
    )
    assert np.isclose(r.beta_bartik, iv.beta)


def test_rotemberg_by_groups():
    data, sh, g, cl = simulate(n=300, s=12, seed=5, pi=2.0)
    r = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"])
    groups = dict(zip(sh.columns, np.repeat(["A", "B", "C"], 4), strict=True))
    agg = r.by(groups)
    t = agg.table
    assert list(t.index) == ["A", "B", "C"]
    assert np.isclose(t["alpha"].sum(), 1.0)
    assert np.isclose(np.sum(t["alpha"] * t["beta"]), r.beta_bartik)
    a = r.table.loc[[k for k, v in groups.items() if v == "B"]]
    assert np.isclose(t.loc["B", "g"], np.sum(a["alpha"] * a["g"]) / a["alpha"].sum())
    assert agg.top(1).index[0] in "ABC"
    assert isinstance(agg.summary(), pd.Series)
    assert np.allclose(r.by(np.repeat([0, 1], 6)).table["alpha"].sum(), 1.0)
    with pytest.raises(KeyError):
        r.by({"ind00": "A"})
    with pytest.raises(ValueError):
        agg.visual_iv()


def test_rotemberg_complete_shares_note_and_demeaning():
    data, sh, g, cl = simulate(n=300, s=10, seed=6, complete=True, pi=2.0)
    r = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g)
    assert any("centred" in n for n in r.notes)
    shifted = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g + 3.0)
    assert np.isclose(shifted.beta_bartik, r.beta_bartik)  # estimate invariant
    assert not np.allclose(shifted.table["alpha"], r.table["alpha"])  # weights are not
    d1 = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, demean_shocks=True)
    d2 = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g + 3.0, demean_shocks=True)
    assert np.allclose(d1.table["alpha"], d2.table["alpha"])
    assert np.isclose(d1.beta_bartik, r.beta_bartik)
    assert np.isclose(d1.table["g"].mean(), 0.0)


def test_rotemberg_plots(strong):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    data, sh, g, cl = strong
    r = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"])
    assert r.plot("beta_F", min_f=1.0) is not None
    assert r.plot("visual_iv") is not None
    with pytest.raises(ValueError):
        r.plot("pie")


def _manual_kclass(data, sh, kappa_fn, controls=("c1",)):
    z = np.column_stack([np.ones(len(data))] + [data[c] for c in controls])
    w = np.ones(len(data))
    y = wls_residuals(data["y"].to_numpy(), z, w)
    x = wls_residuals(data["x"].to_numpy(), z, w)
    s = wls_residuals(sh.to_numpy(), z, w)
    p = s @ np.linalg.pinv(s)
    kappa = kappa_fn(y, x, p)
    m = np.eye(len(y)) - p
    return (x @ (np.eye(len(y)) - kappa * m) @ y) / (x @ (np.eye(len(y)) - kappa * m) @ x), kappa


def test_share_iv_estimators_against_direct_formulas(strong):
    data, sh, g, cl = strong
    b2, _ = _manual_kclass(data, sh, lambda y, x, p: 1.0)
    r2 = ssiv.share_iv(data, y="y", endog="x", shares=sh, controls=["c1"])
    assert np.isclose(r2.beta, b2)
    assert r2.n_instruments == sh.shape[1] and r2.overid_df == sh.shape[1] - 1

    def liml(y, x, p):
        w = np.column_stack([y, x])
        a = w.T @ w
        return np.min(np.linalg.eigvals(np.linalg.solve(a - w.T @ p @ w, a)).real)

    bl, kl = _manual_kclass(data, sh, liml)
    rl = ssiv.share_iv(data, y="y", endog="x", shares=sh, controls=["c1"], estimator="liml")
    assert np.isclose(rl.beta, bl) and np.isclose(rl.kappa, kl) and rl.kappa >= 1
    rf = ssiv.share_iv(data, y="y", endog="x", shares=sh, controls=["c1"], estimator="fuller")
    assert np.isclose(rf.kappa, kl - 1.0 / (len(data) - sh.shape[1] - 2))
    # Sargan: n R^2 of 2SLS residuals on the instruments
    z = np.column_stack([np.ones(len(data)), data["c1"]])
    w = np.ones(len(data))
    e = wls_residuals(data["y"].to_numpy(), z, w) - b2 * wls_residuals(data["x"].to_numpy(), z, w)
    s = wls_residuals(sh.to_numpy(), z, w)
    pe = s @ np.linalg.lstsq(s, e, rcond=None)[0]
    assert np.isclose(r2.sargan, len(e) * (e @ pe) / (e @ e))
    assert 0 <= r2.hansen_j_p <= 1 and 0 <= r2.sargan_p <= 1
    assert "2SLS" in repr(r2)


def test_share_iv_just_identified_cases(strong):
    data, sh, g, cl = strong
    one = sh[["ind02"]]
    r = ssiv.share_iv(data, y="y", endog="x", shares=one, controls=["c1"], estimator="liml")
    rot = ssiv.rotemberg(data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"])
    assert np.isclose(r.kappa, 1.0)
    assert np.isclose(r.beta, rot.table.loc["ind02", "beta"])
    assert r.overid_df == 0 and np.isnan(r.hansen_j)


def test_share_iv_drops_collinear_share_and_notes():
    data, sh, g, cl = simulate(n=200, s=30, seed=8, complete=True, pi=2.0)
    r = ssiv.share_iv(data, y="y", endog="x", shares=sh, region_cluster="region")
    assert r.n_instruments == 29 and r.n_instruments_dropped == 1
    assert np.isnan(r.hansen_j)  # 4 clusters < 29 instruments
    assert any("clusters" in n for n in r.notes)
    assert any("many instruments" in n for n in r.notes)
    with pytest.raises(ValueError, match="estimator"):
        ssiv.share_iv(data, y="y", endog="x", shares=sh, estimator="gmm")


def test_share_iv_against_linearmodels(strong):
    lm = pytest.importorskip("linearmodels.iv")
    data, sh, g, cl = strong
    exog = pd.DataFrame({"const": 1.0, "c1": data["c1"]})
    for clus in (None, "state"):
        kw = (
            dict(cov_type="robust", debiased=True)
            if clus is None
            else dict(cov_type="clustered", clusters=data[clus], debiased=True)
        )
        m = lm.IV2SLS(data["y"], exog, data["x"], sh, weights=data["w"]).fit(**kw)
        r = ssiv.share_iv(
            data, y="y", endog="x", shares=sh, controls=["c1"], weights="w", region_cluster=clus
        )
        assert np.isclose(r.beta, m.params["x"]) and np.isclose(r.se, m.std_errors["x"])
        gk = {} if clus is None else dict(weight_type="clustered", clusters=data[clus])
        gm = lm.IVGMM(data["y"], exog, data["x"], sh, weights=data["w"], **gk).fit()
        assert np.isclose(r.hansen_j, gm.j_stat.stat)
        liml = lm.IVLIML(data["y"], exog, data["x"], sh, weights=data["w"]).fit(**kw)
        rl = ssiv.share_iv(
            data,
            y="y",
            endog="x",
            shares=sh,
            controls=["c1"],
            weights="w",
            region_cluster=clus,
            estimator="liml",
        )
        assert np.isclose(rl.beta, liml.params["x"]) and np.isclose(rl.kappa, liml.kappa)
        # linearmodels uses the 2SLS projection in the middle of the sandwich; ssiv uses
        # the k-class transform in both places. They differ only through kappa - 1.
        assert abs(rl.se / liml.std_errors["x"] - 1) < 5 * (rl.kappa - 1) + 1e-12


def test_compare_share_estimators(strong):
    data, sh, g, cl = strong
    out = ssiv.compare_share_estimators(
        data, y="y", endog="x", shares=sh, shocks=g, controls=["c1"], weights="w"
    )
    assert list(out.index) == ["OLS", "Bartik IV", "2SLS", "LIML", "Fuller"]
    iv = ssiv.ivreg_ss(
        data,
        y="y",
        endog="x",
        instrument="z",
        shares=sh,
        controls=["c1"],
        weights="w",
        method="ehw",
        small_sample="stata",
    )
    assert np.isclose(out.loc["Bartik IV", "beta"], iv.beta)
    assert np.isclose(out.loc["Bartik IV", "se"], iv.se["ehw"])
    ols = ssiv.reg_ss(data, y="y", x="x", shares=sh, controls=["c1"], weights="w", method="ehw")
    assert np.isclose(out.loc["OLS", "beta"], ols.beta)
    assert np.isclose(out.loc["OLS", "se"], ols.se["ehw"])
    assert out.attrs["n_instruments"] == sh.shape[1]
    assert np.allclose(out["ci_high"] - out["beta"], out["beta"] - out["ci_low"])


def test_balance_shares(strong):
    data, sh, g, cl = strong
    data = data.assign(lag=np.random.default_rng(9).normal(size=len(data)), ind01=sh["ind01"])
    b = ssiv.balance_shares(
        data, ["lag", "c1"], shares=sh, sectors=["ind01", "ind04"], controls=["region"]
    )
    assert list(b.index.names) == ["sector", "covariate"]
    assert len(b) == 4
    ref = ssiv.reg_ss(data, y="lag", x="ind01", shares=sh, controls=["region"], method="ehw")
    assert np.isclose(b.loc[("ind01", "lag"), "coef"], ref.beta)
    assert np.isclose(b.loc[("ind01", "lag"), "se"], ref.se["ehw"])
    bc = ssiv.balance_shares(data, ["lag"], shares=sh, sectors=["ind01"], region_cluster="state")
    refc = ssiv.reg_ss(
        data, y="lag", x="ind01", shares=sh, region_cluster="state", method="region_cluster"
    )
    assert np.isclose(bc["se"].iloc[0], refc.se["region_cluster"])
    with pytest.raises(KeyError):
        ssiv.balance_shares(data, ["lag"], shares=sh, sectors=["nope"])
