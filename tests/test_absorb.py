"""Absorbed fixed effects give the same results as dummy variables."""

import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import ssiv
from ssiv._linalg import Absorber


@pytest.fixture
def panel():
    data, sh, g, cl = simulate(n=600, s=30, seed=21, pi=2.0)
    rng = np.random.default_rng(5)
    data["unit"] = rng.integers(0, 60, size=len(data))  # 60 levels, unbalanced
    data["period"] = rng.integers(0, 6, size=len(data))
    data["ss"] = ssiv.share_sum(sh)
    data["unit_trait"] = data["unit"] * 0.1  # constant within unit: collinear with its FE
    return data, sh, g, cl


def _close(a, b, tol=1e-7):
    return np.allclose(a, b, rtol=tol, atol=tol)


def test_reg_ss_one_way_equals_dummies(panel):
    data, sh, g, cl = panel
    common = dict(y="y", x="z", shares=sh, controls=["c1", "ss"], weights="w",
                  region_cluster="state", sector_cluster=cl)  # fmt: skip
    a = ssiv.reg_ss(data, absorb="unit", **common)
    b = ssiv.reg_ss(data, **{**common, "controls": ["c1", "ss", "unit"]}, categorical=["unit"])
    assert _close(a.beta, b.beta)
    assert _close(a.table[["se", "ci_low", "ci_high"]].to_numpy(),
                  b.table[["se", "ci_low", "ci_high"]].to_numpy())  # fmt: skip


def test_ivreg_ss_two_way_equals_dummies(panel):
    data, sh, g, cl = panel
    common = dict(y="y", endog="x", instrument="z", shares=sh, controls=["c1", "ss"],
                  sector_cluster=cl, region_cluster="state", small_sample="stata")  # fmt: skip
    a = ssiv.ivreg_ss(data, absorb=["unit", "period"], **common)
    b = ssiv.ivreg_ss(
        data,
        **{**common, "controls": ["c1", "ss", "unit", "period"]},
        categorical=["unit", "period"],
    )
    assert _close(a.beta, b.beta)
    assert _close(a.table["se"].to_numpy(), b.table["se"].to_numpy())
    assert _close(a.table.loc["akm0", "ci_low"], b.table.loc["akm0", "ci_low"])


def test_cluster_correction_skips_nested_fixed_effects(panel):
    data, sh, g, cl = panel
    data = data.assign(cluster=data["unit"] // 3)  # units nested in clusters
    common = dict(y="y", x="z", shares=sh, controls=["c1"], region_cluster="cluster",
                  method="region_cluster")  # fmt: skip
    a = ssiv.reg_ss(data, absorb="unit", **common)
    b = ssiv.reg_ss(data, **{**common, "controls": ["c1", "unit"]}, categorical=["unit"])
    n, p_dummies, p_absorb = len(data), 1 + 1 + 59 + 1, 1 + 1  # (c1, x) only when nested
    ratio = (a.se["region_cluster"] / b.se["region_cluster"]) ** 2
    assert _close(ratio, (n - p_dummies) / (n - p_absorb))
    assert _close(a.beta, b.beta)


def test_collinear_control_dropped_with_note(panel):
    data, sh, g, cl = panel
    r = ssiv.reg_ss(
        data, y="y", x="z", shares=sh, controls=["c1", "unit_trait"], absorb="unit", method="ehw"
    )
    assert any("unit_trait" in n for n in r.notes)
    b = ssiv.reg_ss(data, y="y", x="z", shares=sh, controls=["c1"], absorb="unit", method="ehw")
    assert _close(r.beta, b.beta) and _close(r.se["ehw"], b.se["ehw"])


def test_shock_level_and_balance_units_equal_dummies(panel):
    data, sh, g, cl = panel
    kw = dict(shares=sh, shocks=g, weights="w", sector_cluster=cl, shock_constant=True)
    a = ssiv.shock_level_iv(data, y="y", endog="x", controls=["ss"], absorb="period", **kw)
    b = ssiv.shock_level_iv(
        data, y="y", endog="x", controls=["ss", "period"], categorical=["period"], **kw
    )
    assert (
        _close(a.beta, b.beta) and _close(a.se, b.se) and _close(a.first_stage_f, b.first_stage_f)
    )
    ba = ssiv.balance_units(data, ["c1"], controls=["ss"], absorb="period", **kw)
    bb = ssiv.balance_units(data, ["c1"], controls=["ss", "period"], categorical=["period"], **kw)
    assert _close(ba.to_numpy(float), bb.to_numpy(float))


def test_share_based_tools_equal_dummies(panel):
    data, sh, g, cl = panel
    kw = dict(y="y", endog="x", shares=sh, shocks=g, weights="w")
    ra = ssiv.rotemberg(data, controls=["c1"], absorb=["unit", "period"], **kw)
    rb = ssiv.rotemberg(
        data, controls=["c1", "unit", "period"], categorical=["unit", "period"], **kw
    )
    assert _close(ra.table.to_numpy(), rb.table.to_numpy(), tol=1e-6)
    ca = ssiv.compare_share_estimators(data, controls=["c1"], absorb="period", **kw)
    cb = ssiv.compare_share_estimators(
        data, controls=["c1", "period"], categorical=["period"], **kw
    )
    assert _close(ca.to_numpy(), cb.to_numpy())
    assert _close(ca.attrs["hansen_j"], cb.attrs["hansen_j"])
    sa = ssiv.balance_shares(data, ["c1"], shares=sh, sectors=["ind03"], absorb="unit")
    sb = ssiv.balance_shares(
        data, ["c1"], shares=sh, sectors=["ind03"], controls=["unit"], categorical=["unit"]
    )
    assert _close(sa.to_numpy(float), sb.to_numpy(float))


def test_multi_shock_iv_equals_dummies(panel):
    data, sh, g, cl = panel
    a_ = np.random.default_rng(8).uniform(size=len(data))
    sha = sh.mul(a_, axis=0)
    data = data.assign(a=a_, xa=data["x"] * a_, ssa=ssiv.share_sum(sha))
    kw = dict(y="y", endog=["x", "xa"], instruments=[(sh, g), (sha, g)], sector_cluster=cl)
    ma = ssiv.multi_shock_iv(data, controls=["ss", "ssa", "a"], absorb="period", **kw)
    mb = ssiv.multi_shock_iv(
        data, controls=["ss", "ssa", "a", "period"], categorical=["period"], **kw
    )
    assert _close(ma.table.to_numpy(), mb.table.to_numpy())


def test_absorber_degrees_of_freedom_match_dummy_rank():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 8, 200)
    b = rng.integers(0, 5, 200)
    # two disconnected blocks: levels a<4 only meet b<2, a>=4 only meet b>=2
    b2 = np.where(a < 4, b % 2, 2 + b % 3)
    for f1, f2 in [(a, b), (a, b2)]:
        ab = Absorber([f1, f2], np.ones(200))
        d = np.column_stack(
            [pd.get_dummies(f1).to_numpy(float), pd.get_dummies(f2).to_numpy(float)]
        )
        assert ab.df == np.linalg.matrix_rank(d)
    one = Absorber([a], np.ones(200))
    assert one.df == 8


def test_demeaning_converges_on_unbalanced_two_way():
    rng = np.random.default_rng(1)
    n = 2000
    f1, f2 = rng.integers(0, 150, n), rng.integers(0, 40, n)
    w = rng.uniform(0.5, 2, n)
    x = rng.normal(size=(n, 3))
    ab = Absorber([f1, f2], w)
    xd = ab.demean(x)
    d = np.column_stack([pd.get_dummies(f1).to_numpy(float), pd.get_dummies(f2).to_numpy(float)])
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(d * sw, x * sw, rcond=None)[0]
    assert np.allclose(xd, x - d @ coef, atol=1e-8)
    assert ab.converged


def test_missing_fixed_effect_rows_dropped(panel):
    data, sh, g, cl = panel
    data = data.astype({"unit": float})
    data.loc[:9, "unit"] = np.nan
    r = ssiv.reg_ss(data, y="y", x="z", shares=sh, controls=["ss"], absorb="unit", method="ehw")
    assert r.n == len(data) - 10
