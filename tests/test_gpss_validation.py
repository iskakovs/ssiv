"""Replication of the Rotemberg-weight results of Goldsmith-Pinkham, Sorkin and Swift.

Targets come from the authors' replication repository (github.com/paulgp/bartik-weight):

* ``R-code/example_ADH.md``: output of their R function ``bw()`` on the
  ``bartik.weight`` package data (first rows and top-five industries);
* ``output/rotemberg_summary_adh.tex``: their summary table for the ADH
  application with Borusyak-Hull-Jaravel shares and shocks (weights summed
  over the two periods).

The data are not bundled. Run ``scripts/fetch_gpss.sh <dir>`` (curl and base R)
and set ``SSIV_GPSS_DIR=<dir>``; otherwise these tests are skipped.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ssiv

GPSS = os.environ.get("SSIV_GPSS_DIR")
pytestmark = pytest.mark.skipif(
    not GPSS or not (Path(GPSS) / "ADH_master.csv").exists(), reason="set SSIV_GPSS_DIR to run"
)


@pytest.fixture(scope="module")
def bw_package():
    d = Path(GPSS)
    master = pd.read_csv(d / "ADH_master.csv")
    local = pd.read_csv(d / "ADH_local_wide.csv")
    glob = pd.read_csv(d / "ADH_global.csv", dtype={"ind": str})
    shares = local.drop(columns=["czone", "year"])
    names = [f"t{y}_sh_ind_{i}" for y, i in zip(glob["year"], glob["ind"], strict=True)]
    assert list(shares.columns) == names
    shocks = pd.Series(glob["trade_"].to_numpy(), index=names)
    controls = [
        "reg_midatl", "reg_encen", "reg_wncen", "reg_satl", "reg_escen", "reg_wscen",
        "reg_mount", "reg_pacif", "l_sh_popedu_c", "l_sh_popfborn", "l_sh_empl_f",
        "l_sh_routine33", "l_task_outsource", "t2", "l_shind_manuf_cbp",
    ]  # fmt: skip
    return ssiv.rotemberg(
        master,
        y="d_sh_empl_mfg",
        endog="d_tradeusch_pw",
        shares=shares,
        shocks=shocks,
        controls=controls,
        weights="timepwt48",
    )


def test_bw_first_rows(bw_package):
    # example_ADH.md, printed output of bw() (3 significant digits)
    alpha = [-0.00102, -0.0104, 0.000000663, 0.0000676, 0.0, 0.0000218, 0.00000474,
             0.0000286, -0.00188, -0.000357]  # fmt: skip
    beta = [-2.80, -1.06, 7.74, 8.82, 3.93, -0.0432, 13.6, 29.0, 0.923, 1.59]
    t = bw_package.table.iloc[:10]
    assert np.allclose(t["alpha"], alpha, rtol=5e-3, atol=1e-12)
    assert np.allclose(t["beta"], beta, rtol=5e-3)


def test_bw_top_five(bw_package):
    # example_ADH.md, "Top five Rotemberg weight industries"
    top = bw_package.top(5)
    assert [c.split("_")[-1] for c in top.index] == ["3571", "3944", "3651", "3661", "3577"]
    assert np.allclose(top["g"], [189.117, 320.636, 218.216, 94.577, 41.678], atol=5e-4)
    assert np.allclose(top["alpha"], [0.140, 0.098, 0.055, 0.051, 0.047], atol=5e-4)
    assert np.allclose(top["beta"], [-0.620, -0.179, -0.147, -0.308, -0.232], atol=5e-4)


@pytest.fixture(scope="module")
def bhj_version():
    d = Path(GPSS)
    adh = pd.read_csv(d / "ADHdata_AKM.csv")
    adh["year"] = np.where(adh["t2"].astype(str).str.upper() == "TRUE", 2000, 1990)
    adh["t2"] = (adh["year"] == 2000).astype(float)
    sh = pd.read_stata(d / "Lshares.dta")
    g = pd.read_stata(d / "shocks.dta")
    # industries 2141 and 3761 have zero shocks in both years and are dropped (as in GPSS)
    sh = sh[~sh["sic87dd"].isin([2141, 3761])]
    g = g[~g["sic87dd"].isin([2141, 3761])]

    def col(df):
        return (
            "t" + df["year"].astype(int).astype(str) + "_" + df["sic87dd"].astype(int).astype(str)
        )

    sh = sh.assign(col=col(sh))
    g = g.assign(col=col(g))
    wide = sh.pivot_table(
        index=["czone", "year"], columns="col", values="ind_share", aggfunc="sum", fill_value=0.0
    ).reindex(columns=g["col"].tolist(), fill_value=0.0)
    adh = adh.set_index(["czone", "year"]).loc[wide.index].reset_index()
    controls = ["l_sh_popedu_c", "l_sh_popfborn", "l_sh_empl_f", "l_sh_routine33",
                "l_task_outsource", "l_shind_manuf_cbp", "t2", "division"]  # fmt: skip
    r = ssiv.rotemberg(
        adh,
        y="d_sh_empl_mfg",
        endog="shock",
        shares=wide.reset_index(drop=True),
        shocks=pd.Series(g["g"].to_numpy(float), index=g["col"].tolist()),
        controls=controls,
        categorical=["division"],
        weights="weights",
    )
    return r


def test_summary_table_panels(bhj_version):
    r = bhj_version
    t = r.table
    # Panel C: weights by year
    by_year = t["alpha"].groupby(t.index.str[1:5]).sum()
    assert np.allclose(by_year[["1990", "2000"]], [0.017, 0.983], atol=5e-4)
    agg = r.by(t.index.str[6:])
    a = agg.table
    # Panel A: negative and positive weights (industries, summed over years)
    assert np.isclose(a["alpha"][a["alpha"] < 0].sum(), -0.067, atol=5e-4)
    assert np.isclose(a["alpha"][a["alpha"] > 0].sum(), 1.067, atol=5e-4)
    # Panel D: top five industries
    top = agg.top(5)
    assert list(top.index) == ["3571", "3944", "3651", "3661", "3577"]
    assert np.allclose(top["alpha"], [0.183, 0.138, 0.085, 0.066, 0.060], atol=5e-4)
    assert np.allclose(top["g"], [186.231, 243.794, 187.718, 92.922, 34.982], atol=5e-4)
    assert np.allclose(top["beta"], [-0.619, -0.126, 0.174, -0.315, -0.303], atol=5e-4)
    # Panel E: alpha-weighted sums and means of beta for positive and negative weights
    pos = a["alpha"] > 0
    ab = a["alpha"] * a["beta"]
    assert np.isclose(ab[~pos].sum(), -0.014, atol=5e-4)
    assert np.isclose(ab[pos].sum(), -0.582, atol=5e-4)
    assert np.isclose(a["beta"][~pos].mean(), -0.036, atol=5e-4)
    assert np.isclose(a["beta"][pos].mean(), -1.170, atol=5e-4)
