import numpy as np
import pandas as pd
import pytest
from conftest import simulate

import ssiv


@pytest.fixture
def results():
    data, sh, g, cl = simulate(n=400, s=30, seed=3, pi=2.0)
    data["ss"] = ssiv.share_sum(sh)
    a = ssiv.ivreg_ss(
        data, y="y", endog="x", instrument="z", shares=sh, controls=["ss"],
        region_cluster="state", sector_cluster=cl,
    )  # fmt: skip
    b = ssiv.shock_level_iv(
        data, y="y", endog="x", shares=sh, shocks=g, controls=["ss"], shock_constant=True
    )
    c = ssiv.share_iv(data, y="y", endog="x", shares=sh, controls=["ss"], estimator="liml")
    return a, b, c


def test_frame_layout(results):
    a, b, c = results
    t = ssiv.regression_table([a, b, c], names=["AKM", "BHJ", "LIML"], format="frame")
    assert list(t.columns) == ["AKM", "BHJ", "LIML"]
    assert t.index[0] == "x"
    assert t.loc["x", "AKM"] == f"{a.beta:.3f}"
    assert t.loc["  SE: AKM", "AKM"] == f"({a.se['akm']:.3f})"
    assert t.loc["  SE: Exposure-robust (shock level)", "BHJ"] == f"({b.se:.3f})"
    assert t.loc["95% CI (AKM0)", "AKM"].startswith("[")
    assert t.loc["Effective shocks", "BHJ"] == f"{b.effective_n_shocks:.1f}"
    assert t.loc["Observations", "LIML"] == "400"
    assert t.loc["Sectors", "BHJ"] == ""


def test_markdown_and_latex(results):
    a, b, c = results
    md = ssiv.regression_table([a, b], rename={"x": "Exposure"}, se=("akm",), ci=None)
    lines = md.splitlines()
    assert lines[0] == "| | (1) | (2) |" and lines[2].startswith("| Exposure |")
    assert "Robust (EHW)" not in md and "CI" not in md
    tex = ssiv.regression_table(
        [a, b], format="latex", caption="Effect on y_1 (in %)", label="tab:main"
    )
    assert tex.startswith("\\begin{table}") and "\\toprule" in tex and "\\bottomrule" in tex
    assert "y\\_1 (in \\%)" in tex and "\\label{tab:main}" in tex
    assert "$-$" in tex or a.beta > 0
    assert a.to_latex().count("\\begin{tabular}") == 1
    assert b.to_markdown().startswith("| | (1) |")
    assert c.to_markdown(digits=2).count("|") > 10


def test_multi_result_and_infinite_interval():
    data, sh, g, cl = simulate(n=300, s=20, seed=4, weak=True)
    data["ss"] = ssiv.share_sum(sh)
    r = ssiv.ivreg_ss(data, y="y", endog="x", instrument="z", shares=sh, controls=["ss"],
                      method=["ehw", "akm0"])  # fmt: skip
    if np.isinf(r.table.loc["akm0", "ci_low"]):
        assert "∞" in r.to_markdown()
        assert "\\infty" in r.to_latex()
    a = np.random.default_rng(1).uniform(size=len(data))
    sha = sh.mul(a, axis=0)
    data = data.assign(a=a, xa=data["x"] * a, ssa=ssiv.share_sum(sha))
    m = ssiv.multi_shock_iv(data, y="y", endog=["x", "xa"], instruments=[(sh, g), (sha, g)],
                            controls=["ss", "ssa", "a"])  # fmt: skip
    t = ssiv.regression_table([m], format="frame")
    assert list(t.index[:4]) == ["x", "  SE: Exposure-robust (shock level)", "xa",
                                 "  SE: Exposure-robust (shock level)"]  # fmt: skip


def test_errors(results):
    a, b, c = results
    with pytest.raises(ValueError):
        ssiv.regression_table([])
    with pytest.raises(ValueError):
        ssiv.regression_table([a], names=["one", "two"])
    with pytest.raises(ValueError):
        ssiv.regression_table([a], format="html")
    with pytest.raises(TypeError):
        ssiv.regression_table([pd.Series([1.0])])
