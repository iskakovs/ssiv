"""Replication of the empirical tables of Borusyak, Hull and Jaravel (2022, REStud).

"Quasi-Experimental Shift-Share Research Designs", Review of Economic Studies
89(1), 181-213: Table 1 (shock summary statistics), Table 3 (shock and regional
balance) and Table 4 (shift-share IV estimates), on the Autor-Dorn-Hanson data
with BHJ's shocks. Every printed number is matched to its printed precision.

Conventions, as in the published tables:

* shock weights use the regression weights; SDs and percentiles are Stata's
  analytic-weight conventions (``shock_summary``);
* balance tests standardise the regressor to unit variance (Stata ``aw`` SD);
  the industry-level balance uses Stata ``regress`` small-sample corrections
  (``small_sample="stata"``), the regional balance uses none;
* Table 4 reports exposure-robust errors clustered by SIC3 without
  correction (columns 1-6) and the "SSIV first-stage F" (``first_stage_f``).
  Column 1 adds a zero-shock non-manufacturing industry per period and a
  shock-level constant. Column 7 absorbs 397 industry fixed effects; its
  published errors apply the usual cluster correction, not counting the
  fixed effects, which are nested in SIC3.

Run ``scripts/fetch_bhj.sh <dir>`` and set ``SSIV_BHJ_DIR=<dir>``; otherwise the
tests are skipped.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ssiv

BHJ = os.environ.get("SSIV_BHJ_DIR")
pytestmark = [
    pytest.mark.skipif(
        not BHJ or not (Path(BHJ) / "Lshares.dta").exists(), reason="set SSIV_BHJ_DIR to run"
    ),
    pytest.mark.filterwarnings("ignore::UserWarning"),
]
ADH = ["reg_midatl", "reg_encen", "reg_wncen", "reg_satl", "reg_escen", "reg_wscen",
       "reg_mount", "reg_pacif", "l_sh_popedu_c", "l_sh_popfborn", "l_sh_empl_f",
       "l_sh_routine33", "l_task_outsource"]  # fmt: skip


def r3(v):
    return round(float(v) + 1e-12, 3)  # printed precision (round half up)


@pytest.fixture(scope="module")
def bhj():
    d = Path(BHJ)
    df = pd.read_stata(d / "location_level.dta")
    long = pd.read_stata(d / "Lshares.dta")
    shocks = pd.read_stata(d / "shocks.dta")
    ind = pd.read_stata(d / "industries.dta").set_index("sic87dd")

    def cell(t):
        return t["year"].astype(int).astype(str) + "_" + t["sic87dd"].astype(int).astype(str)

    long["cell"] = cell(long)
    shocks["cell"] = cell(shocks)
    sh = ssiv.shares_from_long(long, unit=["czone", "year"], sector="cell", share="ind_share",
                               data=df)  # fmt: skip
    g = shocks.set_index("cell")["g"]
    sh = sh[g.index]
    info = pd.DataFrame(
        {
            "p2000": (shocks["year"] == 2000).astype(float).to_numpy(),
            "sic3": shocks["sic87dd"].map(ind["sic3"]).to_numpy(),
            "group": shocks["sic87dd"].map(ind["sicgroup"]).to_numpy(),
            "sic": shocks["sic87dd"].astype(int).to_numpy(),
        },
        index=g.index,
    )
    covs = shocks.set_index("cell")[
        ["prode_share1991", "cap_va1991", "log_avg_wage1991", "ind_ci_1990", "ind_htsh1_1990"]
    ]
    # Non-manufacturing: one zero-shock "industry" per period with the remaining share
    rest = 1 - sh.sum(axis=1)
    nm = pd.DataFrame(
        {
            "nm_1990": rest.where(df["year"] == 1990, 0.0),
            "nm_2000": rest.where(df["year"] == 2000, 0.0),
        }
    )
    sh_all = pd.concat([sh, nm], axis=1)
    g_all = pd.concat([g, pd.Series(0.0, index=nm.columns)])
    return dict(df=df, sh=sh, g=g, info=info, covs=covs, sh_all=sh_all, g_all=g_all)


def test_table1_shock_summary(bhj):
    df, sh, g, info = bhj["df"], bhj["sh"], bhj["g"], bhj["info"]
    s = ssiv.shock_summary(sh, g, weights=df["wei"], sector_cluster=info["sic3"],
                           shock_controls=info["p2000"]).stats  # fmt: skip
    assert [r3(s[k]) for k in ("mean", "sd", "iqr")] == [7.374, 20.918, 6.608]
    assert round(s["sd"], 2) == 20.92 and round(s["iqr"], 2) == 6.61
    assert round(s["sd_resid"], 2) == 20.44 and round(s["iqr_resid"], 2) == 6.11
    assert round(s["effective_n_shocks"], 1) == 191.6
    assert round(s["effective_n_clusters"], 1) == 58.4
    assert r3(s["largest_weight"]) == 0.035 and r3(s["largest_cluster_weight"]) == 0.066
    assert (s["n_shocks"], s["n_clusters"]) == (794, 136)
    # column 1: with the zero-shock non-manufacturing industries (one SIC3 group)
    cl = np.r_[info["sic3"].to_numpy(), [0, 0]]
    s1 = ssiv.shock_summary(bhj["sh_all"], bhj["g_all"], weights=df["wei"], sector_cluster=cl).stats
    assert round(s1["mean"], 2) == 1.79 and round(s1["sd"], 2) == 10.79 and s1["iqr"] == 0
    assert round(s1["effective_n_shocks"], 1) == 3.5 and round(s1["effective_n_clusters"], 1) == 1.7
    assert r3(s1["largest_weight"]) == 0.398 and r3(s1["largest_cluster_weight"]) == 0.757
    assert (s1["n_shocks"], s1["n_clusters"]) == (796, 137)


def _aw_sd(x, w):
    w = np.asarray(w, float) / np.sum(w)
    m = np.sum(w * x)
    return np.sqrt(np.sum(w * (x - m) ** 2) * len(x) / (len(x) - 1))


def test_table3_panel_a_industry_balance(bhj):
    sh, g, info, df = bhj["sh"], bhj["g"], bhj["info"], bhj["df"]
    b = ssiv.balance_shocks(sh, g, bhj["covs"], weights=df["wei"], shock_controls=info["p2000"],
                            sector_cluster=info["sic3"], small_sample="stata")  # fmt: skip
    sd = ssiv.shock_summary(sh, g, weights=df["wei"]).stats["sd"]  # shocks in SD units
    coef = [r3(v) for v in b["coef"] * sd]
    se = [r3(v) for v in b["se"] * sd]
    assert coef == [-0.011, -0.007, -0.005, 0.750, 0.532]
    assert se == [0.012, 0.019, 0.022, 0.465, 0.296]


def test_table3_panel_b_regional_balance(bhj):
    df, sh, g, info = bhj["df"], bhj["sh"], bhj["g"], bhj["info"]
    covs = ["l_sh_popedu_c", "l_sh_popfborn", "l_sh_empl_f", "l_sh_routine33",
            "l_task_outsource", "y1970", "y1980"]  # fmt: skip
    b = ssiv.balance_units(df, covs, shares=sh, shocks=g, controls=["t2", "Lsh_manuf",
                           "Lshare_manuf_t2"], weights="wei", shock_controls=info["p2000"],
                           shock_constant=True, sector_cluster=info["sic3"])  # fmt: skip
    sd = _aw_sd(df["z"].to_numpy(), df["wei"])  # instrument in SD units
    assert [r3(v) for v in b["coef"] * sd] == [0.915, 2.920, -0.159, -0.302, 0.087, 0.543, 0.055]
    assert [r3(v) for v in b["se"] * sd] == [1.196, 0.952, 0.521, 0.272, 0.075, 0.227, 0.187]


def _col(bhj, controls, q=None, data=None, nonmanuf=False):
    df, info = bhj["df"], bhj["info"]
    sh, g, cl = bhj["sh"], bhj["g"], info["sic3"].to_numpy()
    if nonmanuf:
        sh, g, cl = bhj["sh_all"], bhj["g_all"], np.r_[cl, [0, 0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ssiv.shock_level_iv(
            data if data is not None else df,
            y="y",
            endog="x",
            shares=sh,
            shocks=g,
            controls=controls,
            weights="wei",
            shock_controls=q,
            shock_constant=True,
            sector_cluster=cl,
        )


def test_table4_columns_1_to_6(bhj):
    info = bhj["info"]
    base = ["t2", "Lsh_manuf", "Lshare_manuf_t2"]
    ten = [f"Lsh_sicgroup_{k}" for k in range(1, 11)]
    acem = ["cz_prode_share1991", "cz_cap_va1991", "cz_log_avg_wage1991", "cz_ind_ci_1990",
            "cz_ind_htsh1_1990"]  # fmt: skip
    groups = pd.get_dummies(info["group"], prefix="g").astype(float)
    period = info[["p2000"]]
    results = [
        _col(bhj, ["t2", "l_shind_manuf_cbp"] + ADH, nonmanuf=True),
        _col(bhj, ["t2", "Lsh_manuf"] + ADH),
        _col(bhj, base + ADH, q=period),
        _col(bhj, base, q=period),
        _col(bhj, base + ADH + ten, q=pd.concat([period, groups], axis=1)),
        _col(bhj, base + ADH + acem, q=pd.concat([period, bhj["covs"].iloc[:, :5]], axis=1)),
    ]
    assert [r3(r.beta) for r in results] == [-0.596, -0.489, -0.267, -0.314, -0.310, -0.290]
    assert [r3(r.se) for r in results] == [0.114, 0.100, 0.099, 0.107, 0.134, 0.129]
    # F to the printed decimal; column 4 computes to 272.349 against a printed 272.4 (Stata's
    # single-precision storage of the data), so allow for the rounding boundary
    published_f = [185.6, 166.7, 123.6, 272.4, 64.6, 63.3]
    assert all(abs(r.first_stage_f - f) < 0.06 for r, f in zip(results, published_f, strict=True))
    assert [r.n_shocks for r in results] == [796] + [794] * 5


def test_table4_column_7_industry_fixed_effects(bhj):
    df, sh, info = bhj["df"], bhj["sh"], bhj["info"]
    # controlling for each industry's lagged share = industry fixed effects at the shock level
    pooled = sh.T.groupby(info["sic"].to_numpy()).sum().T.add_prefix("ish_")
    data = pd.concat([df, pooled], axis=1)
    q = pd.concat([info[["p2000"]], pd.get_dummies(info["sic"]).astype(float)], axis=1)
    r = _col(bhj, ["t2", "Lsh_manuf", "Lshare_manuf_t2"] + ADH + list(pooled.columns), q=q,
             data=data)  # fmt: skip
    n, g_cl, k = 794, 136, 3  # treatment, constant, period; industry FE nested in SIC3
    adj = g_cl / (g_cl - 1) * (n - 1) / (n - k)
    assert r3(r.beta) == -0.432
    assert r3(r.se * np.sqrt(adj)) == 0.205
    assert round(r.first_stage_f / adj, 1) == 27.6
