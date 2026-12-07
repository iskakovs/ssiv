import numpy as np
import pandas as pd
import pytest

import ssiv


@pytest.fixture
def levels():
    rng = np.random.default_rng(0)
    x0 = pd.DataFrame(
        rng.integers(1, 50, size=(6, 4)).astype(float),
        index=[f"r{i}" for i in range(6)],
        columns=["a", "b", "c", "d"],
    )
    x0.iloc[0, 3] = 0.0
    x1 = x0 * rng.uniform(0.8, 1.4, size=x0.shape)
    return x0, x1


def test_share_aggregate_aligns_by_label(sim):
    data, sh, g, cl = sim
    q = pd.DataFrame({"skill": np.arange(sh.shape[1], dtype=float)}, index=sh.columns)
    agg = ssiv.share_aggregate(sh, q.iloc[::-1])
    assert list(agg.columns) == ["agg_skill"]
    assert np.allclose(agg["agg_skill"], sh.to_numpy() @ q["skill"].to_numpy())
    agg2 = ssiv.share_aggregate(sh.to_numpy(), q["skill"].to_numpy())
    assert np.allclose(agg2.iloc[:, 0], agg["agg_skill"])
    # aggregating a constant gives the sum of shares
    one = pd.Series(1.0, index=sh.columns, name="one")
    assert np.allclose(ssiv.share_aggregate(sh, one)["agg_one"], ssiv.share_sum(sh))
    with pytest.raises(KeyError):
        ssiv.share_aggregate(sh, q.iloc[1:])
    with pytest.raises(ValueError):
        ssiv.share_aggregate(sh.to_numpy(), np.ones(3))


def test_from_levels_matches_apportioning_formula(levels):
    x0, x1 = levels
    dx = (x1 - x0).sum(axis=0)
    out = ssiv.from_levels(x0, dx)
    assert np.allclose(out.shares.sum(axis=1), 1.0)
    # z_l = sum_k (X_lk / X_k) dX_k / X_l (BHJ 2025, equation 5)
    z_app = (x0.div(x0.sum(axis=0), axis=1) * dx).sum(axis=1) / x0.sum(axis=1)
    assert np.allclose(ssiv.bartik(out.shares, out.shocks), z_app)
    # national totals from outside the sample
    nat = x0.sum(axis=0) * 2
    out2 = ssiv.from_levels(x0, dx, national_initial=nat)
    assert np.allclose(out2.shocks, dx / nat)
    with pytest.raises(ValueError):
        ssiv.from_levels(x0 * 0, dx)


def test_bartik_leave_out_matches_loop(levels):
    x0, x1 = levels
    z = ssiv.bartik_leave_out(x0, x1)
    a0, a1 = x0.to_numpy(), x1.to_numpy()
    for i in range(len(x0)):
        others = np.arange(len(x0)) != i
        g = (a1[others].sum(0) - a0[others].sum(0)) / a0[others].sum(0)
        s = a0[i] / a0[i].sum()
        assert np.isclose(z.iloc[i], s @ g)
    # leaving out groups
    groups = np.array([0, 0, 1, 1, 2, 2])
    zg = ssiv.bartik_leave_out(x0, x1, groups=groups)
    for i in range(len(x0)):
        others = groups != groups[i]
        g = (a1[others].sum(0) - a0[others].sum(0)) / a0[others].sum(0)
        assert np.isclose(zg.iloc[i], (a0[i] / a0[i].sum()) @ g)


def test_bartik_leave_out_sector_only_in_own_group():
    x0 = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 0.0]})
    x1 = x0 * 1.1
    with pytest.warns(UserWarning, match="only in their own group"):
        z = ssiv.bartik_leave_out(x0, x1)
    assert np.isnan(z.iloc[0]) and np.isclose(z.iloc[1], 0.1)
    with pytest.raises(ValueError):
        ssiv.bartik_leave_out(x0, x1.iloc[:1])


def test_compound_shares(sim):
    data, sh, g, cl = sim
    rng = np.random.default_rng(2)
    e = rng.uniform(size=(5, len(sh)))
    comp = ssiv.compound_shares(e, sh)
    assert np.allclose(ssiv.bartik(comp, g), e @ ssiv.bartik(sh, g).to_numpy())
    e_df = pd.DataFrame(e, index=[f"j{i}" for i in range(5)], columns=sh.index)
    comp2 = ssiv.compound_shares(e_df.iloc[:, ::-1], sh)
    assert np.allclose(comp2.to_numpy(), comp.to_numpy())
    assert list(comp2.index) == list(e_df.index)
    with pytest.raises(ValueError):
        ssiv.compound_shares(e[:, :-1], sh.to_numpy())


def test_recenter_linear_instrument_has_expectation_mean_shock(sim):
    data, sh, g, cl = sim
    a = sh.to_numpy()
    r = ssiv.recenter(lambda v: a @ v, g, n_draws=4000, seed=1)
    expected = a.sum(axis=1) * g.mean()  # exact mean over all permutations
    assert np.allclose(r["instrument"], a @ g.to_numpy())
    assert np.max(np.abs(r["expected"] - expected)) < 0.05
    assert np.allclose(r["recentered"], r["instrument"] - r["expected"])


def test_recenter_strata_and_reproducibility(sim):
    data, sh, g, cl = sim
    a = sh.to_numpy()
    strata = cl % 2
    gv = g.to_numpy().copy()
    gv[strata == 1] = 5.0  # constant within stratum 1
    gv[strata == 0] = 1.0  # constant within stratum 0
    r = ssiv.recenter(lambda v: np.log(a @ v), gv, n_draws=10, strata=strata)
    assert np.allclose(r["recentered"], 0.0)  # permutations within strata change nothing
    f = lambda v: pd.Series(np.log1p(np.abs(a @ v)), index=sh.index)  # noqa: E731
    r1 = ssiv.recenter(f, g, n_draws=50, seed=7)
    r2 = ssiv.recenter(f, g, n_draws=50, seed=7)
    assert r1.equals(r2) and r1.index.equals(sh.index)
    with pytest.raises(ValueError):
        ssiv.recenter(f, g, n_draws=0)
    with pytest.raises(ValueError):
        ssiv.recenter(f, g, strata=strata[:-1])
