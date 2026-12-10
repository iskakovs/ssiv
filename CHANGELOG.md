# Changelog

## 0.4.0 — 2026-12-08

Formulas, the BHJ (2022) tables, and a Colab notebook.

* **Formulas**: every estimator (`reg_ss`, `ivreg_ss`, `shock_level_iv`, `rotemberg`,
  `share_iv`, `compare_share_estimators`, `multi_shock_iv`) takes a formula in
  fixest/pyfixest syntax, `"y ~ c1 + C(state) | region + year^state | x ~ z"`, as an
  alternative to the keyword arguments; the formula may also come before the data. When
  the instrument is built from shares and shocks, a named instrument column is checked
  against `shares @ shocks`.
* **Validation against BHJ (2022)**: every printed number in Tables 1, 3 and 4 of
  Borusyak, Hull and Jaravel, "Quasi-Experimental Shift-Share Research Designs" (REStud),
  is reproduced from their ADH data (`tests/test_bhj2022_tables.py`, run in CI).
* **First-stage F** (changed): `ShockLevelResult.first_stage_f` is now the "SSIV
  first-stage F" of BHJ (2022, Table 4), the squared t-statistic of the first stage with
  exposure-robust errors; `first_stage_coef` and `first_stage_se` refer to that first
  stage. The previous statistic (aggregated treatment on the shocks) is
  `shock_first_stage_f`.
* `small_sample="stata"` in `shock_level_iv` and `balance_shocks`, for Stata-style
  corrections at the shock level.
* **Collinear shares** (fix): the column-dropping rule for AKM now applies R's `lm`
  tolerance in every case; before, a fast path skipped it for nearly collinear share
  matrices. ssiv also warns when the share matrix is nearly singular, where AKM errors are
  unstable (e.g. 4-digit industries by period), and points to shock-level errors.
* **Colab**: the plots notebook has an "Open in Colab" button and installs ssiv when it is
  missing.
* Documentation: a Formulas recipe; the BHJ (2022) tables on the Validation page.

## 0.3.0 — 2026-12-08

Fixed effects, data checks, tables, a third validation and a documentation site.

* **Fixed effects**: every estimator takes `absorb=` (e.g. `["region", "year"]`).
  High-dimensional fixed effects are removed by weighted alternating projections, with
  the same estimates and standard errors as dummies. Small-sample corrections count
  their degrees of freedom (exactly for two sets, with disconnected groups), and do not
  count fixed effects nested in the region clusters, as fixest and reghdfe do.
* **Data checks**: `ShareDataWarning` for missing shares (rows dropped), negative shares
  and rows summing above one. Clearer errors when shocks do not match the share columns
  (naming the missing labels), for missing shocks of used sectors, duplicate sector
  labels and share matrices of the wrong length. Warnings now point at the user's line.
  `shock_level_iv` notes a weak first stage or few effective shocks.
* **Tables for papers**: `regression_table` puts results of `reg_ss`, `ivreg_ss`,
  `shock_level_iv`, `multi_shock_iv` and `share_iv` side by side, with several kinds of
  standard errors, AKM0 intervals and shock-level diagnostics, as LaTeX (booktabs),
  Markdown or a DataFrame. Results also have `to_latex()` and `to_markdown()`.
* **Long data**: `shares_from_long` builds the share matrix from (unit, sector, share)
  rows, aligned to the regression data.
* **Example data**: `ssiv.datasets.simulate()`, a region × period panel with a known
  effect, used in the documentation.
* **Validation**: shock-level estimation reproduces the worked examples of Borusyak, Hull
  and Jaravel's `ssaggregate` on their ADH data (`tests/test_bhj_validation.py`,
  `scripts/fetch_bhj.sh`), run in CI with the ShiftShareSE and GPSS validations.
* **Documentation site** (MkDocs Material, deployed to GitHub Pages): the checklists,
  recipes for typical designs, a notebook with the Rotemberg plots, the validation
  results, conventions and the API reference. Every code block in the docs is tested.
* `ShockLevelResult` and `ShareIVResult` record the treatment name; `ShockLevelResult`
  has `notes`.
* Removed the stray `ssiv-0.2.0.patch` from the repository.

## 0.2.0 — 2026-12-07

The checklists of Borusyak, Hull and Jaravel (2025), "A Practical Guide to Shift-Share
Instruments" (*Journal of Economic Perspectives* 39(1)), in code.

Exogenous shocks

* `shock_summary`: shock descriptives with importance weights, effective number of
  shocks and of shock clusters, statistics of residualised shocks.
* `balance_shocks` and `balance_units`: balance tests at the shock level and at the
  location level (exposure-robust, through the shock-level regression).
* `multi_shock_iv`: several shift-share instruments with different shares and shocks at
  the same level, with the exposure-robust covariance of BHJ (2025, Appendix B.1).
  Covers interaction terms and direct-plus-spillover designs.
* `heterogeneity_weights`: implicit weights on locations and shocks under heterogeneous
  effects (Appendix A.2).
* `share_sum(shares, by=period)` for the incomplete-shares control in panels, and
  `share_aggregate` for share-weighted shock-level controls.
* `IncompleteSharesWarning` from `reg_ss`, `ivreg_ss`, `shock_level_iv`,
  `balance_units` and `multi_shock_iv` when the shares do not sum to a constant and
  their sum is not controlled for.
* `ShockLevelResult` reports the number of observations used (`n_obs`).

Exogenous shares

* `rotemberg` now also reports each share's first-stage and reduced-form coefficients
  and first-stage F (robust or clustered). It adds `RotembergResult.by` (weights summed
  over periods, as in GPSS), `visual_iv` and `plot` (optional matplotlib), and
  `demean_shocks` for complete shares.
* `share_iv` and `compare_share_estimators`: all shares as instruments with 2SLS, LIML
  and Fuller, plus Sargan and Hansen J overidentification tests.
* `balance_shares`: balance tests for individual shares.

Constructing instruments

* `from_levels` (rewrite apportioning instruments), `bartik_leave_out` (leave-one-out
  or leave-group-out shocks), `compound_shares` (shift-share averages of shift-share
  variables), `recenter` (permutation recentring of nonlinear transformations, Borusyak
  and Hull, 2023).

Validation and documentation

* Rotemberg weights reproduce the published replication output of Goldsmith-Pinkham,
  Sorkin and Swift on the ADH data (`tests/test_gpss_validation.py`,
  `scripts/fetch_gpss.sh`), run in CI.
* Share-instrument estimators are cross-checked against linearmodels in CI.
* README: a table mapping each checklist step to a function, a worked example, and the
  Zenodo DOI. The ADH example runs the exogenous-shocks checklist.

## 0.1.2 — 2026-11-17

* Citation metadata: abstract, release date, keywords and references, used by Zenodo for the archived record and DOI and by GitHub's "Cite this repository".

## 0.1.1 — 2026-11-17

* README: badges, install from PyPI, links that work on the PyPI page.

## 0.1.0 — 2026-11-16

First public release (alpha).

* `reg_ss` and `ivreg_ss`: OLS and IV with a shift-share variable, with homoskedastic,
  EHW, region-clustered, AKM and AKM0 inference (Adão, Kolesár and Morales, 2019),
  sector clustering, regression weights, categorical controls, small-sample options and
  collinear-share handling.
* `rotemberg`: Rotemberg weights and sector-level just-identified estimates
  (Goldsmith-Pinkham, Sorkin and Swift, 2020).
* `aggregate` and `shock_level_iv`: shock-level aggregation and IV with robust or
  clustered errors, first-stage F, effective number of shocks (Borusyak, Hull and
  Jaravel, 2022).
* `bartik`, `share_sum`, `recover_shocks`: building blocks.
* Validation against the published ShiftShareSE results on the Autor, Dorn and Hanson
  data, run in CI.
