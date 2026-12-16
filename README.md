# ssiv

[![CI](https://github.com/iskakovs/ssiv/actions/workflows/ci.yml/badge.svg)](https://github.com/iskakovs/ssiv/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ssiv.svg)](https://pypi.org/project/ssiv/)
[![Python](https://img.shields.io/pypi/pyversions/ssiv.svg)](https://pypi.org/project/ssiv/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/iskakovs/ssiv/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24291795.svg)](https://doi.org/10.5281/zenodo.24291795)
[![arXiv](https://img.shields.io/badge/arXiv-2612.20221-b31b1b.svg)](https://arxiv.org/abs/2612.20221)
[![Docs](https://img.shields.io/badge/docs-iskakovs.github.io%2Fssiv-blue)](https://iskakovs.github.io/ssiv/)

**Shift-share (Bartik) instrumental variables in Python**: exposure-robust inference
(AKM / AKM0), Rotemberg weights, shock-level estimation, and the diagnostics of both
checklists in Borusyak, Hull and Jaravel's (2025) practical guide, in one package. With
fixest-style formulas, high-dimensional fixed effects, data checks and publication tables.

**Documentation, recipes and plots: <https://iskakovs.github.io/ssiv/>**

> Status: alpha (v0.4.1). The API may change before 1.0.

## Why

Shift-share instruments, `z_l = Σ_n s_ln g_n`, combine local exposure shares with sector
shocks. They are used everywhere from trade and labour economics to regional and urban
studies. Since 2019, three papers have changed how they should be estimated and reported:

* **Adão, Kolesár and Morales (2019)**: conventional standard errors are too small,
  because regions with similar sector mixes have correlated errors. They propose the
  AKM and AKM0 confidence intervals.
* **Goldsmith-Pinkham, Sorkin and Swift (2020)**: the Bartik estimate is a weighted
  sum of sector-level estimates; Rotemberg weights show which sectors drive it.
* **Borusyak, Hull and Jaravel (2022)**: with quasi-random shocks, the estimate equals
  a shock-level regression, which gives exposure-robust inference and diagnostics.

Borusyak, Hull and Jaravel's (2025) *practical guide* turns this literature into two
checklists, one for designs that rest on many exogenous shocks and one for designs that
rest on exogenous shares. These methods are implemented in R, Stata, MATLAB and Julia,
but not in Python. `ssiv` brings them to Python, together with both checklists,
implemented from the papers and validated against four published sources: ShiftShareSE,
the Goldsmith-Pinkham–Sorkin–Swift replication files, Borusyak–Hull–Jaravel's
`ssaggregate` examples, and every number in Tables 1, 3 and 4 of Borusyak, Hull and
Jaravel (2022) (see Validation below).

## Install

```bash
pip install ssiv
```

The development version from GitHub:

```bash
pip install "ssiv @ git+https://github.com/iskakovs/ssiv"
```

Python 3.11+, with `numpy` and `pandas` only. For the plots, `pip install "ssiv[plot]"`
(adds matplotlib).

## Quick start

```python
import numpy as np
import pandas as pd

import ssiv

# Simulated data: 500 regions, 40 sectors, incomplete shares, true effect -0.5
rng = np.random.default_rng(1)
n, s = 500, 40
shares = pd.DataFrame(
    rng.dirichlet(np.full(s, 0.1), n) * rng.uniform(0.4, 0.9, (n, 1)),
    columns=[f"sector{j}" for j in range(s)],
)
shocks = pd.Series(rng.normal(size=s), index=shares.columns)

data = pd.DataFrame(
    {
        "z": ssiv.bartik(shares, shocks),  # shift-share instrument
        "S": ssiv.share_sum(shares),  # sum of shares (control with incomplete shares)
        "c": rng.normal(size=n),
    }
)
u = rng.normal(size=n)  # unobserved confounder: OLS would be biased
data["x"] = 1.5 * data.z + 0.3 * data.c + u + rng.normal(scale=0.5, size=n)
data["y"] = -0.5 * data.x + 0.2 * data.c + u + rng.normal(scale=0.5, size=n)

# 1. IV with exposure-robust inference
res = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    shares=shares,
    controls=["c", "S"],
    method=["ehw", "akm", "akm0"],
)
print(res)

# 2. Which sectors drive the estimate?
rw = ssiv.rotemberg(data, y="y", endog="x", shares=shares, shocks=shocks, controls=["c", "S"])
print(rw.top(5))

# 3. Shock-level estimation (identical point estimate)
sl = ssiv.shock_level_iv(
    data, y="y", endog="x", shares=shares, shocks=shocks, controls=["c", "S"], shock_constant=True
)
print(sl)
```

## Following the practical guide

Borusyak, Hull and Jaravel (2025) summarise their advice in two checklists. Each step
that can be computed has a function:

| Exogenous shocks | `ssiv` |
|---|---|
| Control for shock-level confounders `q_k` through `Σ_k s_lk q_k` (step 2) | `share_aggregate` |
| Control for the sum of shares when shares are incomplete, by period in panels (step 3) | `share_sum(shares, by=period)`; `IncompleteSharesWarning` when it is missing |
| Describe the shocks: importance weights, effective number of shocks and clusters (step 5) | `shock_summary` |
| Balance tests for the shocks and for the instrument (step 6) | `balance_shocks`, `balance_units` |
| Exposure-robust inference and first-stage F (step 7) | `shock_level_iv`, `ivreg_ss` (AKM/AKM0) |
| Several shift-share instruments, interactions, spillovers (A.9, A.10, B.1) | `multi_shock_iv` |
| Which locations and shocks carry the estimate with heterogeneous effects (A.2) | `heterogeneity_weights` |

| Exogenous shares | `ssiv` |
|---|---|
| Which shares drive the estimate: Rotemberg weights, summed over periods (step 3) | `rotemberg`, `RotembergResult.by` |
| Balance tests for the shares with the largest weights (step 4) | `balance_shares` |
| Per-share first stages, the "visual IV" plot, estimates against first-stage F (step 5) | `RotembergResult.visual_iv`, `.plot` |
| Other ways of combining the shares: 2SLS, LIML, Fuller; overidentification tests (step 5) | `share_iv`, `compare_share_estimators` |
| Leave-one-out national growth rates (A.12) | `bartik_leave_out` |

Building the instrument correctly:

| | `ssiv` |
|---|---|
| Rewrite an "apportioning" instrument as shares and shocks (A.5) | `from_levels` |
| Shift-share averages of shift-share variables, e.g. spatial spillovers (A.7) | `compound_shares` |
| Recentre logs and other nonlinear transformations (A.8; Borusyak and Hull, 2023) | `recenter` |

Continuing the quick-start example:

```python
# Exogenous shocks: the shocks are the observations of the design
print(ssiv.shock_summary(shares, shocks))

sector_vars = pd.DataFrame({"pre_trend": rng.normal(size=s)}, index=shares.columns)
print(ssiv.balance_shocks(shares, shocks, sector_vars))  # shocks should not predict it

data["y_lag"] = rng.normal(size=n)  # pre-period outcome, for a pre-trend test
print(
    ssiv.balance_units(
        data, ["y_lag"], shares=shares, shocks=shocks, controls=["S"], shock_constant=True
    )
)

# Exogenous shares: balance of the influential shares, other ways to combine them
print(ssiv.balance_shares(data, ["y_lag"], shares=shares, sectors=rw.top(3).index))
print(
    ssiv.compare_share_estimators(
        data, y="y", endog="x", shares=shares, shocks=shocks, controls=["c", "S"]
    )
)

# Several shift-share instruments: does the effect vary with a regional characteristic?
data["a"] = rng.uniform(size=n)
data["xa"] = data.x * data.a
shares_a = shares.mul(data.a, axis=0)  # a * z is a shift-share with shares a * s
data["Sa"] = ssiv.share_sum(shares_a)
m = ssiv.multi_shock_iv(
    data,
    y="y",
    endog=["x", "xa"],
    instruments=[(shares, shocks), (shares_a, shocks)],
    controls=["c", "S", "a", "Sa"],
)
print(m)
```

On the Autor, Dorn and Hanson data, `examples/adh_replication.py` runs the
exogenous-shocks checklist. There are about 184 effective industry-period shocks and 58
effective 3-digit clusters. Adding the share-sum control by period, as the guide
recommends, moves the IV estimate for total employment from −0.77 to −0.15.

## Formulas, panels, fixed effects and tables

Every estimator takes a formula in fixest/pyfixest syntax,
`"y ~ controls | fixed effects | x ~ z"`, or the same model as keywords, with `absorb=`
for high-dimensional fixed effects (removed by alternating projections, with the same
results as dummies). `regression_table` puts results side by side as LaTeX or Markdown:

```python
data, shares, shocks, sectors = ssiv.datasets.simulate()  # region x period panel
share_sums = ssiv.share_sum(shares, by=data["period"])  # incomplete shares, by period
data = data.join(share_sums)
controls = ["c", *share_sums.columns]
groups = sectors["group"].to_numpy()  # correlated shocks within groups

iv = ssiv.ivreg_ss(  # a formula, as in fixest/pyfixest
    data,
    "y ~ c + share_sum_1 + share_sum_2 | region + period | x ~ z",
    shares=shares,
    region_cluster="state",
    sector_cluster=groups,
)
sl = ssiv.shock_level_iv(
    data,
    y="y",
    endog="x",
    shares=shares,
    shocks=shocks,
    controls=controls,
    absorb="region",
    sector_cluster=groups,
)
print(ssiv.regression_table([iv, sl], names=["Two-way FE", "Shock level"], se=("akm",)))
```

The [documentation](https://iskakovs.github.io/ssiv/) has recipes for typical designs:
formulas, panels with incomplete shares, balance tests, Rotemberg diagnostics with plots,
several instruments and interactions, and building instruments. The plots notebook runs
on Colab:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iskakovs/ssiv/blob/main/docs/notebooks/plots.ipynb)

## What is included

| Function | What it does | Reference |
|---|---|---|
| `reg_ss` | OLS with a shift-share regressor | AKM (2019) |
| `ivreg_ss` | IV with a shift-share instrument | AKM (2019) |
| formulas (all estimators) | `"y ~ c + C(g) \| fe1 + fe1^fe2 \| x ~ z"`, as in fixest/pyfixest | — |
| `absorb=` (all estimators) | High-dimensional fixed effects by alternating projections | — |
| `aggregate` | Exposure-weighted shock-level aggregates (the `ssaggregate` step) | BHJ (2022) |
| `shock_level_iv` | Shock-level IV with robust or clustered errors, null-imposed (weak-IV-robust) set, first-stage F, effective number of shocks | BHJ (2022), AKM (2019) |
| `multi_shock_iv` | Several shift-share instruments (different shares, same shock level), exposure-robust covariance | BHJ (2025, B.1) |
| `shock_summary` | Shock descriptives with importance weights; effective number of shocks and clusters | BHJ (2022, 2025) |
| `balance_shocks`, `balance_units` | Balance tests at the shock and location level | BHJ (2022, 2025) |
| `heterogeneity_weights` | Implicit weights on locations and shocks under heterogeneous effects | BHJ (2025, A.2) |
| `rotemberg` | Rotemberg weights, per-share estimates, first stages, reduced forms and F-statistics | GPSS (2020) |
| `share_iv`, `compare_share_estimators` | All shares as instruments: 2SLS, LIML, Fuller; Sargan and Hansen J | GPSS (2020), BHJ (2025) |
| `balance_shares` | Balance tests for individual shares | GPSS (2020), BHJ (2025) |
| `bartik`, `share_sum`, `share_aggregate` | The instrument and its controls | BHJ (2022) |
| `from_levels`, `bartik_leave_out`, `compound_shares`, `recenter` | Constructing instruments | BHJ (2025); Borusyak and Hull (2023) |
| `recover_shocks` | Recover shocks from an aggregated instrument | — |
| `shares_from_long` | Share matrix from long data (unit, sector, share) | — |
| `regression_table`, `.to_latex()`, `.to_markdown()` | Tables for papers: several kinds of SEs, AKM0 intervals, shock-level diagnostics | — |
| `datasets.simulate` | A synthetic region × period panel with a known effect | — |

`reg_ss` and `ivreg_ss` report five kinds of inference side by side:

| `method` | Inference |
|---|---|
| `"homosk"` | homoskedastic |
| `"ehw"` | heteroskedasticity-robust (Eicker–Huber–White) |
| `"region_cluster"` | clustered by region groups (`region_cluster=`) |
| `"akm"` | Adão–Kolesár–Morales, optionally clustering sectors (`sector_cluster=`) |
| `"akm0"` | AKM with the null imposed: test inversion, valid with weak instruments |

Plots (`RotembergResult.plot`) need `matplotlib` (`pip install "ssiv[plot]"`);
everything else needs only `numpy` and `pandas`.

## Validation

`ssiv` reproduces the published output of the R package
[ShiftShareSE](https://github.com/kolesarm/ShiftShareSE) on the Autor, Dorn and Hanson
(2013) data. That covers the first stage, reduced form and IV, under all five methods:
every estimate, standard error and confidence bound matches to the 7 printed digits.

| IV: effect of import exposure on employment | ShiftShareSE (R) | ssiv |
|---|---|---|
| Estimate | −0.7742267 | −0.7742267 |
| EHW s.e. | 0.1647892 | 0.1647892 |
| AKM s.e. | 0.2403730 | 0.2403730 |
| AKM0 95% CI | [−1.6903240, −0.3893132] | [−1.6903240, −0.3893132] |

Rotemberg weights reproduce the replication output of Goldsmith-Pinkham, Sorkin and
Swift ([bartik-weight](https://github.com/paulgp/bartik-weight)). On the ADH
application this covers the first rows and top five industries printed by their R
function, and panels A, C, D and E of their summary table (positive and negative
weights, weights by year, top five industries, weighted estimates), each to the 3
printed decimals:

| Top Rotemberg-weight industries (summed over years) | α (GPSS) | α (ssiv) | β (GPSS) | β (ssiv) |
|---|---|---|---|---|
| Electronic computers | 0.183 | 0.183 | −0.619 | −0.619 |
| Games and toys | 0.138 | 0.138 | −0.126 | −0.126 |
| Household audio and video | 0.085 | 0.085 | 0.174 | 0.174 |
| Telephone apparatus | 0.066 | 0.066 | −0.315 | −0.315 |
| Computer peripherals | 0.060 | 0.060 | −0.303 | −0.303 |

Shock-level estimation reproduces the worked examples of Borusyak, Hull and Jaravel's
`ssaggregate` ([R port](https://github.com/kylebutts/ssaggregate)) on their ADH data:
the aggregates, the shock-level IV, a clustered subsample, the reduced form and a
balance test (with fixest's small-sample factors applied for the comparison):

| Shock-level regression | ssaggregate + fixest (R) | ssiv |
|---|---|---|
| IV estimate | −0.2977470 | −0.2977470 |
| IV s.e. (robust) | 0.093369 | 0.093369 |
| IV on g < 45, s.e. clustered by SIC3 | 0.13941964 | 0.13941964 |
| Reduced form | −0.1927562 | −0.1927562 |

Every number in Tables 1, 3 and 4 of Borusyak, Hull and Jaravel (2022, *REStud*) is
reproduced from their ADH data: shock summary statistics, industry- and region-level
balance tests, and the seven shift-share IV specifications of Table 4 with their
exposure-robust SEs and first-stage F:

| BHJ (2022) Table 4 | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| Coefficient (published = ssiv) | −0.596 | −0.489 | −0.267 | −0.314 | −0.310 | −0.290 | −0.432 |
| SE (published = ssiv) | 0.114 | 0.100 | 0.099 | 0.107 | 0.134 | 0.129 | 0.205 |

To run the validations yourself (two of them need R to read `.rda` files):

```bash
bash scripts/fetch_adh.sh adh_data
bash scripts/fetch_gpss.sh gpss_data
bash scripts/fetch_bhj.sh bhj_data
SSIV_ADH_DIR=adh_data SSIV_GPSS_DIR=gpss_data SSIV_BHJ_DIR=bhj_data pytest
python examples/adh_replication.py adh_data
```

The test suite also checks:
* Exact identities:
  * Rotemberg weights reproduce the Bartik estimate, and the "visual IV" slope equals
    it.
  * The shock-level estimate equals the region-level one, with and without a shock-level
    constant.
  * `multi_shock_iv` with one instrument equals `shock_level_iv`.
  * With several instruments, `multi_shock_iv` gives the location-level IV estimate.
  * Absorbed fixed effects give the same estimates and standard errors as dummies.
  * AKM0 intervals invert the AKM0 test.
* Cross-checks against
  [linearmodels](https://github.com/bashtage/linearmodels): 2SLS estimates and robust
  or clustered errors, LIML/Fuller estimates and κ, and Hansen J statistics.
* A Monte Carlo check: when errors are correlated through common sector exposure,
  intervals from `multi_shock_iv` cover the true values.

## Conventions

* **Small-sample corrections** (`small_sample=`): `"stata"` divides the residual variance
  by `n − p`, uses HC1, and multiplies clustered variances by `G/(G−1)·(n−1)/(n−p)`;
  `"none"` applies none. The defaults follow ShiftShareSE: `"stata"` for `reg_ss`,
  `"none"` for `ivreg_ss`. AKM, AKM0 and shock-level errors never use a correction.
* **AKM**: sector shocks net of controls are estimated by a weighted regression of the
  residualised shift-share variable on the shares. Residual sums are aggregated by sector
  and squared within sector clusters.
* **Collinear shares**: collinear columns are dropped in order, keeping earlier columns,
  with a `CollinearSharesWarning`. This is the same rule as R's `lm`.
* **AKM0** confidence sets come from inverting the test. When identification is weak the
  set can be unbounded, including two disjoint rays `(-inf, a] U [b, inf)`; `akm0_set`
  holds the exact set, which the summary and tables print, and `ci_low` / `ci_high` give
  the interval spanning it. Its "standard error" is that interval's length divided by
  `2z`, as in ShiftShareSE. `shock_level_iv` also reports the null-imposed set computed
  from the shock-level scores (`null_ci_low`, `null_ci_high`, `null_p`).
* **First-stage F** (`shock_level_iv`): the "SSIV first-stage F" of BHJ (2022, Table 4),
  the squared t-statistic of the first stage with exposure-robust errors from its
  shock-level IV representation. `shock_first_stage_f` is the F of the shock-level first
  stage itself (it was `first_stage_f` before 0.4.0).
* **Nearly singular share matrices**: AKM and AKM0 regress on the shares; with many
  narrowly defined sectors the share matrix can be nearly singular, and ssiv warns,
  because AKM errors then become unstable. Shock-level errors and the shock-level
  null-imposed set do not need that regression.
* **Absorbed fixed effects** (`absorb=`): removed by weighted alternating projections.
  Small-sample corrections count their degrees of freedom (exactly for one or two sets,
  allowing for disconnected groups). Fixed effects nested in the region clusters are not
  counted in clustered corrections, as in fixest and reghdfe.
* **Shock-level IV**: without shock-level controls, the estimate is numerically identical
  to the location-level one. With incomplete shares, add `share_sum` as a location
  control and set `shock_constant=True`. The reported `s_n` is the average exposure;
  ssaggregate normalises it to sum to one. The two differ by a constant factor and give
  identical estimates.
* **Incomplete shares**: `reg_ss`, `ivreg_ss`, `shock_level_iv`, `balance_units` and
  `multi_shock_iv` warn (`IncompleteSharesWarning`) when the shares do not sum to a
  constant and their sum is not among the controls. Share-based tools do not warn.
* **Share data**: `ShareDataWarning` flags missing shares (those rows are dropped),
  negative shares and rows summing above one. Shocks are matched to share columns by
  label, and mismatches raise an error naming the missing labels.
* **Shock descriptives** use the importance weights `s_n = Σ_l e_l s_ln / Σ_l e_l`. The
  weighted SD and percentiles follow Stata's conventions for analytic weights.
* **Share instruments**: robust variances of k-class estimators (LIML, Fuller) use the
  k-class transform `(I − κM)x` in both the bread and the meat of the sandwich. The
  Hansen J statistic is the two-step efficient GMM objective, with the weight matrix
  from 2SLS residuals (as in Stata's `ivreg2`). It is not computed when there are more
  instruments than clusters.
* **Rotemberg weights with complete shares**: when the sum of shares is collinear with
  the controls, the weights depend on how the shocks are centred, while the estimate
  does not. `demean_shocks=True` reports the weights for demeaned shocks.

## Roadmap

* Sparse share matrices for very large problems.
* Weak-instrument-robust (Anderson–Rubin) intervals for per-share estimates.
* Many-instrument-robust estimators with share instruments (HFUL, MBTSLS).
* Overidentified models with exposure-robust inference.

## References

* Adão, R., Kolesár, M. and Morales, E. (2019). Shift-Share Designs: Theory and
  Inference. *Quarterly Journal of Economics*, 134(4), 1949–2010.
* Borusyak, K., Hull, P. and Jaravel, X. (2022). Quasi-Experimental Shift-Share Research
  Designs. *Review of Economic Studies*, 89(1), 181–213.
* Borusyak, K., Hull, P. and Jaravel, X. (2025). A Practical Guide to Shift-Share
  Instruments. *Journal of Economic Perspectives*, 39(1), 181–204.
* Borusyak, K. and Hull, P. (2023). Nonrandom Exposure to Exogenous Shocks.
  *Econometrica*, 91(6), 2155–2185.
* Goldsmith-Pinkham, P., Sorkin, I. and Swift, H. (2020). Bartik Instruments: What, When,
  Why, and How. *American Economic Review*, 110(8), 2586–2624.
* Autor, D., Dorn, D. and Hanson, G. (2013). The China Syndrome. *American Economic
  Review*, 103(6), 2121–2168.

## Citation

If you use `ssiv` in research, please cite the paper that describes it, together with the
papers whose methods you use:

> Iskakov, S. (2026). ssiv: Shift-Share Instrumental Variables in Python. arXiv:2612.20221.
> <https://arxiv.org/abs/2612.20221>

```bibtex
@misc{iskakov2026ssiv,
  author        = {Iskakov, Serik},
  title         = {ssiv: Shift-Share Instrumental Variables in {Python}},
  year          = {2026},
  eprint        = {2612.20221},
  archivePrefix = {arXiv},
  primaryClass  = {econ.EM},
  doi           = {10.48550/arXiv.2612.20221},
  url           = {https://arxiv.org/abs/2612.20221}
}
```

To cite the exact version of the code you ran, use its Zenodo DOI as well. The concept DOI
[10.5281/zenodo.24291795](https://doi.org/10.5281/zenodo.24291795) always points to the
latest version, and Zenodo gives each release its own DOI. See
[CITATION.cff](https://github.com/iskakovs/ssiv/blob/main/CITATION.cff) or GitHub's
"Cite this repository" button.

## License

MIT © 2026 Serik Iskakov. The data used for validation are not distributed with this
package. `scripts/fetch_adh.sh` downloads them from the ShiftShareSE repository, and
`scripts/fetch_gpss.sh` from the GPSS replication repository.
