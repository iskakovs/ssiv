import numpy as np
import pandas as pd
import pytest

import ssiv
from ssiv.formula import parse


@pytest.fixture(scope="module")
def ex():
    d, sh, g, sec = ssiv.datasets.simulate(n_regions=200, n_sectors=30)
    d = d.join(ssiv.share_sum(sh, by=d["period"]))
    return d, sh, g, sec["group"].to_numpy()


def test_parse():
    f = parse("y ~ c1 + C(state) + i(year) | region + region^year | x ~ z")
    assert f.y == "y" and f.terms == ["c1", "state", "year"]
    assert f.categorical == ["state", "year"] and f.intercept
    assert f.absorb == ["region", ("region", "year")]
    assert f.endog == ["x"] and f.instruments == ["z"]
    assert parse("y ~ x + c - 1").intercept is False
    assert parse("y ~ 0 + x").terms == ["x"] and not parse("y ~ 0 + x").intercept
    assert parse("y ~ 1 | x1 + x2 ~ 1").endog == ["x1", "x2"]
    assert parse("y ~ c | 0 | x ~ z").absorb == []


@pytest.mark.parametrize(
    "bad, match",
    [
        ("y ~ log(x)", "unsupported term"),
        ("y ~ a:b", "unsupported term"),
        ("y ~ x | x ~ z | region", "must come last"),
        ("y ~ x | a | b", "only one fixed-effects part"),
        ("y x", "a formula looks like"),
        ("y ~ c | ~ z", "at least one endogenous"),
    ],
)
def test_parse_errors(bad, match):
    with pytest.raises(ValueError, match=match):
        parse(bad)


def test_reg_and_iv_equal_keywords(ex):
    d, sh, g, cl = ex
    ctr = ["c", "share_sum_1", "share_sum_2"]
    a = ssiv.reg_ss(d, "z ~ x + c + share_sum_1 + share_sum_2 | region", shares=sh,
                    sector_cluster=cl, method=["ehw", "akm"])  # fmt: skip
    b = ssiv.reg_ss(d, y="z", x="x", controls=ctr, absorb="region", shares=sh, sector_cluster=cl,
                    method=["ehw", "akm"])  # fmt: skip
    assert np.isclose(a.beta, b.beta) and np.allclose(a.table["se"], b.table["se"])
    a = ssiv.ivreg_ss(d, "y ~ c + share_sum_1 + share_sum_2 | region + period | x ~ z",
                      shares=sh, sector_cluster=cl, region_cluster="state")  # fmt: skip
    b = ssiv.ivreg_ss(d, y="y", endog="x", instrument="z", controls=ctr,
                      absorb=["region", "period"], shares=sh, sector_cluster=cl,
                      region_cluster="state")  # fmt: skip
    assert np.isclose(a.beta, b.beta) and np.allclose(a.table["se"], b.table["se"])
    # formula first, data second (as in pyfixest)
    c = ssiv.ivreg_ss("y ~ c + share_sum_1 + share_sum_2 | region + period | x ~ z", d,
                      shares=sh, sector_cluster=cl, region_cluster="state")  # fmt: skip
    assert np.isclose(c.beta, b.beta)


def test_categorical_and_intercept(ex):
    d, sh, g, cl = ex
    a = ssiv.ivreg_ss(d, "y ~ c + C(period) | x ~ z", shares=sh, method=["ehw"])
    b = ssiv.ivreg_ss(d, y="y", endog="x", instrument="z", controls=["c", "period"],
                      categorical=["period"], shares=sh, method=["ehw"])  # fmt: skip
    assert np.isclose(a.beta, b.beta) and np.isclose(a.se["ehw"], b.se["ehw"])
    a = ssiv.ivreg_ss(d, "y ~ c - 1 | x ~ z", shares=sh, method=["ehw"])
    b = ssiv.ivreg_ss(d, y="y", endog="x", instrument="z", controls=["c"], intercept=False,
                      shares=sh, method=["ehw"])  # fmt: skip
    assert np.isclose(a.beta, b.beta)


def test_interacted_fixed_effects(ex):
    d, sh, g, cl = ex
    d = d.assign(state_period=d["state"].astype(str) + "_" + d["period"].astype(str))
    a = ssiv.ivreg_ss(d, "y ~ c | region + state^period | x ~ z", shares=sh, method=["ehw"])
    b = ssiv.ivreg_ss(d, y="y", endog="x", instrument="z", controls=["c"],
                      absorb=["region", "state_period"], shares=sh, method=["ehw"])  # fmt: skip
    assert np.isclose(a.beta, b.beta) and np.isclose(a.se["ehw"], b.se["ehw"])


def test_share_and_shock_tools(ex):
    d, sh, g, cl = ex
    fml = "y ~ c + share_sum_1 + share_sum_2 | region | x ~ z"
    kw = dict(y="y", endog="x", controls=["c", "share_sum_1", "share_sum_2"], absorb="region")
    a = ssiv.shock_level_iv(d, fml, shares=sh, shocks=g, sector_cluster=cl)
    b = ssiv.shock_level_iv(d, shares=sh, shocks=g, sector_cluster=cl, **kw)
    assert np.isclose(a.beta, b.beta) and np.isclose(a.se, b.se)
    a = ssiv.rotemberg(d, fml, shares=sh, shocks=g)
    b = ssiv.rotemberg(d, shares=sh, shocks=g, **kw)
    assert np.allclose(a.table.to_numpy(), b.table.to_numpy(), equal_nan=True)
    a = ssiv.share_iv(d, "y ~ c | period | x ~ 1", shares=sh, estimator="liml")
    b = ssiv.share_iv(d, y="y", endog="x", controls=["c"], absorb="period", shares=sh,
                      estimator="liml")  # fmt: skip
    assert np.isclose(a.beta, b.beta)
    a = ssiv.compare_share_estimators(d, fml, shares=sh, shocks=g)
    b = ssiv.compare_share_estimators(d, shares=sh, shocks=g, **kw)
    assert np.allclose(a.to_numpy(), b.to_numpy())


def test_multi_shock_iv_formula(ex):
    d, sh, g, cl = ex
    a_ = np.random.default_rng(0).uniform(size=len(d))
    sha = sh.mul(a_, axis=0)
    d = d.assign(a=a_, xa=d["x"] * a_, sa=ssiv.share_sum(sha))
    inst = [(sh, g), (sha, g)]
    m1 = ssiv.multi_shock_iv(d, "y ~ a + share_sum_1 + share_sum_2 + sa | region | x + xa ~ 1",
                             instruments=inst, sector_cluster=cl)  # fmt: skip
    m2 = ssiv.multi_shock_iv(d, y="y", endog=["x", "xa"], instruments=inst, sector_cluster=cl,
                             controls=["a", "share_sum_1", "share_sum_2", "sa"],
                             absorb="region")  # fmt: skip
    assert np.allclose(m1.table.to_numpy(), m2.table.to_numpy())


def test_instrument_check_and_errors(ex):
    d, sh, g, cl = ex
    d = d.assign(z_wrong=d["z"] * 1.05)
    with pytest.warns(UserWarning, match="differs from shares @ shocks") as rec:
        ssiv.shock_level_iv(d, "y ~ c | x ~ z_wrong", shares=sh, shocks=g)
    assert rec[0].filename == __file__
    with pytest.raises(TypeError, match="not both"):
        ssiv.ivreg_ss(d, "y ~ c | x ~ z", y="y", shares=sh)
    with pytest.raises(TypeError, match="give y=, endog=, instrument="):
        ssiv.ivreg_ss(d, shares=sh)
    with pytest.raises(KeyError, match="nope"):
        ssiv.ivreg_ss(d, "y ~ nope | x ~ z", shares=sh)
    with pytest.raises(ValueError, match="IV part"):
        ssiv.ivreg_ss(d, "y ~ c", shares=sh)
    with pytest.raises(ValueError, match="no IV part"):
        ssiv.reg_ss(d, "y ~ z | x ~ z", shares=sh)
    with pytest.raises(ValueError, match="one shift-share instrument"):
        ssiv.ivreg_ss(d, "y ~ c | x ~ z + c", shares=sh)
    with pytest.raises(ValueError, match="first regressor"):
        ssiv.reg_ss(d, "y ~ C(period) + z", shares=sh)
    with pytest.raises(TypeError):
        ssiv.ivreg_ss(pd.Series([1.0]), "y ~ c | x ~ z", shares=sh)
