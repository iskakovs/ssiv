"""Replication of the worked examples of ssaggregate (Borusyak, Hull and Jaravel).

The targets are the printed outputs in the README of the R port of ssaggregate
(github.com/kylebutts/ssaggregate), which follows the examples of BHJ's Stata
command on the Autor-Dorn-Hanson data with BHJ's shocks:

* the exposure-weighted aggregates (first rows);
* shock-level IV of ``y`` on ``x`` with period effects, robust standard errors;
* the same on industries with ``g < 45``, clustered by 3-digit industry;
* the reduced form (``y`` on ``z``) and a shock-level balance test.

fixest applies small-sample corrections (``n/(n-K)``, and ``G/(G-1)`` with
clusters, where the sample also counts the "missing industry" rows); ssiv
reports uncorrected exposure-robust errors, so the tests apply the same factors.

The data are not bundled. Run ``scripts/fetch_bhj.sh <dir>`` and set
``SSIV_BHJ_DIR=<dir>``; otherwise these tests are skipped.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ssiv

BHJ = os.environ.get("SSIV_BHJ_DIR")
pytestmark = pytest.mark.skipif(
    not BHJ or not (Path(BHJ) / "Lshares.dta").exists(), reason="set SSIV_BHJ_DIR to run"
)
N, K = 796, 4  # 794 industry-periods plus two "missing industry" rows; 4 coefficients


@pytest.fixture(scope="module")
def bhj():
    d = Path(BHJ)
    df = pd.read_stata(d / "location_level.dta")
    long = pd.read_stata(d / "Lshares.dta")
    shocks = pd.read_stata(d / "shocks.dta")
    ind = pd.read_stata(d / "industries.dta")

    def cell(t):
        return t["year"].astype(int).astype(str) + "_" + t["sic87dd"].astype(int).astype(str)

    long["cell"] = cell(long)
    shocks["cell"] = cell(shocks)
    sh = ssiv.shares_from_long(long, unit=["czone", "year"], sector="cell", share="ind_share",
                               data=df)  # fmt: skip
    g = shocks.set_index("cell")["g"]
    sh = sh[g.index]
    y2000 = pd.Series((shocks["year"] == 2000).astype(float).to_numpy(), index=g.index)
    sic3 = shocks["sic87dd"].map(ind.set_index("sic87dd")["sic3"]).to_numpy()
    return df, sh, g, y2000, sic3


def test_aggregates(bhj):
    df, sh, g, y2000, sic3 = bhj
    agg = ssiv.aggregate(df, shares=sh, variables=["y", "x", "z", "l_sh_routine33"],
                         controls=["t2", "Lsh_manuf"], weights="wei")  # fmt: skip
    head = agg.loc[["1990_2011", "2000_2011", "1990_2015", "2000_2015", "1990_2021", "2000_2021"]]
    # ssaggregate normalises s_n to sum to one; ssiv reports average exposure
    s_norm = head["s_n"] / agg["s_n"].sum()
    assert np.allclose(s_norm, [5.991178e-03, 4.729078e-03, 3.802834e-03, 4.638681e-03,
                                8.723289e-05, 4.436779e-05], rtol=1e-6)  # fmt: skip
    assert np.allclose(head["y"], [0.9038660, 0.5532335, 0.7228411, -0.1133174, 2.2034699,
                                   0.3604907], atol=5e-8)  # fmt: skip
    assert np.allclose(head["x"], [-0.1129257, 0.3898516, -0.4026864, -0.1762856, 0.1183517,
                                   0.2456597], atol=5e-8)  # fmt: skip
    assert np.allclose(head["z"], [-0.15226680, -0.09367913, 0.08561252, -0.34968672,
                                   -0.03164776, -0.39783282], atol=5e-9)  # fmt: skip
    assert np.allclose(head["l_sh_routine33"], [-1.065246, -1.178196, -2.407878, -2.320667,
                                                -2.788844, -1.195864], atol=5e-7)  # fmt: skip


def _iv(bhj, endog, **extra):
    df, sh, g, y2000, sic3 = bhj
    kw = dict(shares=sh, shocks=g, shock_controls=y2000)
    kw.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ssiv.IncompleteSharesWarning)
        return ssiv.shock_level_iv(df, y="y", endog=endog, controls=["t2", "Lsh_manuf"],
                                   weights="wei", shock_constant=True, **kw)  # fmt: skip


def test_shock_level_iv_robust(bhj):
    r = _iv(bhj, "x")
    assert np.isclose(r.beta, -0.2977470, atol=5e-8)
    assert np.isclose(r.se * np.sqrt(N / (N - K)), 0.093369, atol=5e-7)


def test_reduced_form(bhj):
    r = _iv(bhj, "z")
    assert np.isclose(r.beta, -0.1927562, atol=5e-8)
    assert np.isclose(r.se * np.sqrt(N / (N - K)), 0.062478, atol=5e-7)


def test_clustered_subsample(bhj):
    df, sh, g, y2000, sic3 = bhj
    keep = (g < 45).to_numpy()
    r = _iv(bhj, "x", shares=sh.loc[:, keep], shocks=g[keep], shock_controls=y2000[keep],
            sector_cluster=sic3[keep])  # fmt: skip
    n, n_clusters = 757, len(np.unique(sic3[keep])) + 1  # plus the missing-industry cluster
    adj = n_clusters / (n_clusters - 1) * (n - 1) / (n - K)
    assert np.isclose(r.beta, -0.4341225, atol=5e-8)
    assert np.isclose(r.se * np.sqrt(adj), 0.13941964, atol=5e-9)


def test_shock_level_balance(bhj):
    df, sh, g, y2000, sic3 = bhj
    agg = ssiv.aggregate(df, shares=sh, variables=["l_sh_routine33"],
                         controls=["t2", "Lsh_manuf"], weights="wei")  # fmt: skip
    b = ssiv.balance_shocks(sh, g, agg[["l_sh_routine33"]].reindex(sh.columns),
                            weights=df["wei"], shock_controls=y2000)  # fmt: skip
    assert np.isclose(b.loc["l_sh_routine33", "coef"], -0.002129647, atol=5e-10)
    assert np.isclose(b.loc["l_sh_routine33", "se"] * np.sqrt(N / (N - K)), 0.001636, atol=5e-7)
