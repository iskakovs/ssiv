import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import ssiv


def test_mismatched_shock_labels_give_a_hint(sim):
    data, sh, g, cl = sim
    wrong = g.set_axis([int(c[3:]) for c in g.index])  # integer codes vs "indNN" labels
    with pytest.raises(KeyError, match="same sector codes"):
        ssiv.shock_level_iv(data, y="y", endog="x", shares=sh, shocks=wrong)
    with pytest.raises(ValueError, match="40 columns, got 39"):
        ssiv.bartik(sh, g.to_numpy()[:-1])
    with pytest.raises(ValueError, match="duplicate sector labels"):
        ssiv.bartik(sh, pd.concat([g, g.iloc[:1]]))


def test_missing_shocks(sim):
    data, sh, g, cl = sim
    g2 = g.copy()
    g2.iloc[3] = np.nan
    with pytest.raises(ValueError, match="missing shock"):
        ssiv.bartik(sh, g2)
    sh0 = sh.copy()
    sh0.iloc[:, 3] = 0.0  # unused sector: a missing shock is harmless
    assert np.allclose(ssiv.bartik(sh0, g2), sh0.drop(columns=sh.columns[3]) @ g.drop(g.index[3]))


def test_duplicate_share_columns_rejected(sim):
    data, sh, g, cl = sim
    bad = sh.set_axis(list(sh.columns[:-1]) + [sh.columns[0]], axis=1)
    with pytest.raises(ValueError, match="unique sector labels"):
        ssiv.reg_ss(data, y="y", x="z", shares=bad, method="ehw")


def test_wrong_number_of_rows_points_to_long_helper(sim):
    data, sh, g, cl = sim
    with pytest.raises(ValueError, match="shares_from_long"):
        ssiv.reg_ss(data, y="y", x="z", shares=sh.iloc[:-1], method="ehw")


def test_share_data_warnings_point_at_caller(sim):
    data, sh, g, cl = sim
    data = data.assign(ss=ssiv.share_sum(sh))
    nan = sh.copy()
    nan.iloc[0, 0] = np.nan
    with pytest.warns(ssiv.ShareDataWarning, match="fillna") as rec:
        r = ssiv.reg_ss(data, y="y", x="z", shares=nan, controls=["ss"], method="ehw")
    assert rec[0].filename == __file__
    assert r.n == len(data) - 1
    with pytest.warns(ssiv.ShareDataWarning, match="negative"):
        neg = sh.copy()
        neg.iloc[1, 1] = -0.1
        ssiv.rotemberg(data, y="y", endog="x", shares=neg, shocks=g)
    with pytest.warns(ssiv.ShareDataWarning, match="more than one") as rec:
        ssiv.shock_level_iv(data, y="y", endog="x", shares=sh * 100, shocks=g, controls=["ss"])
    assert rec[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", ssiv.ShareDataWarning)
        ssiv.reg_ss(data, y="y", x="z", shares=sh, controls=["ss"], method="ehw")
        # interacted shares may sum above one: multi_shock_iv does not warn
        a = np.linspace(0, 3, len(data))
        sha = sh.mul(a, axis=0)
        data2 = data.assign(a=a, xa=data["x"] * a, ssa=ssiv.share_sum(sha))
        ssiv.multi_shock_iv(
            data2, y="y", endog=["x", "xa"], instruments=[(sh, g), (sha, g)],
            controls=["ss", "ssa", "a"],
        )  # fmt: skip


def test_shock_level_notes():
    data, sh, g, cl = simulate(n=300, s=6, seed=2, weak=True)
    data = data.assign(ss=ssiv.share_sum(sh))
    r = ssiv.shock_level_iv(data, y="y", endog="x", shares=sh, shocks=g, controls=["ss"])
    text = repr(r)
    assert "weak first stage" in text and "few effective shocks" in text


def test_no_variation_message_mentions_fixed_effects(sim):
    data, sh, g, cl = sim
    data = data.assign(zc=data["region"].astype(float))  # varies only by region
    with pytest.raises(ValueError, match="fixed effects"):
        ssiv.reg_ss(data, y="y", x="zc", shares=sh, absorb="region", method="ehw")


def test_shares_from_long_roundtrip_and_alignment(sim):
    data, sh, g, cl = sim
    data = data.assign(rid=np.arange(len(data)) + 1000)
    long = (
        sh.assign(rid=data["rid"])
        .melt(id_vars="rid", var_name="sector", value_name="share")
        .query("share > 0")
        .sample(frac=1.0, random_state=0)
    )
    wide = ssiv.shares_from_long(long, unit="rid", sector="sector", share="share", data=data)
    assert wide.index.equals(data.index)
    assert np.allclose(wide[sh.columns].to_numpy(), sh.to_numpy())
    a = ssiv.reg_ss(data, y="y", x="z", shares=wide, method="ehw")
    b = ssiv.reg_ss(data, y="y", x="z", shares=sh, method="ehw")
    assert np.isclose(a.beta, b.beta)
    # without data: one row per unit, sorted
    w2 = ssiv.shares_from_long(long, unit="rid", sector="sector", share="share")
    assert len(w2) == len(data) and w2.index.is_monotonic_increasing


def test_shares_from_long_panel_and_errors():
    long = pd.DataFrame(
        {
            "region": [1, 1, 2, 2, 1],
            "year": [2000, 2000, 2000, 2000, 2010],
            "sector": ["a", "b", "a", "c", "a"],
            "share": [0.2, 0.3, 0.5, 0.1, 0.4],
        }
    )
    data = pd.DataFrame({"region": [2, 1, 1, 2], "year": [2000, 2010, 2000, 2010]})
    with pytest.warns(UserWarning, match="no shares"):
        w = ssiv.shares_from_long(
            long, unit=["region", "year"], sector="sector", share="share", data=data
        )
    assert list(w.columns) == ["a", "b", "c"]
    assert np.allclose(w.to_numpy(), [[0.5, 0, 0.1], [0.4, 0, 0], [0.2, 0.3, 0], [0, 0, 0]])
    with pytest.raises(ValueError, match="duplicated"):
        ssiv.shares_from_long(
            pd.concat([long, long.iloc[:1]]), unit=["region", "year"], sector="sector",
            share="share",
        )  # fmt: skip
    with pytest.raises(KeyError):
        ssiv.shares_from_long(long, unit="county", sector="sector", share="share")
    with pytest.raises(ValueError, match="several rows"):
        ssiv.shares_from_long(
            long.query("year == 2000"), unit="region", sector="sector", share="share", data=data
        )
