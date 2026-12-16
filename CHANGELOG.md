# Changelog

## 0.4.1 — 2026-12-16

Exact AKM0 sets and a null-imposed interval at the shock level.

* **AKM0 sets that are two rays are now reported exactly.** With a weak instrument the
  AKM0 confidence set can be two disjoint rays, `(-inf, a] U [b, inf)`. Earlier versions
  printed it as the whole real line, which could contradict the AKM0 p-value: in the
  test example the p-value of `beta = 0` is 0.038, yet the printed set contained zero.
  `ShiftShareResult.akm0_set` now holds the exact set; `summary()`, the notes and
  `regression_table` show the union. The `ci_low` and `ci_high` columns are unchanged:
  they give the interval spanning the set. P-values were always exact.
* **Null-imposed confidence set in `shock_level_iv`.** New fields `null_ci_low`,
  `null_ci_high`, `null_p` and `null_set`: the AKM0 construction of Adão, Kolesár and
  Morales (2019, Remark 6), an Anderson-Rubin-type test inverted in closed form, computed
  from the shock-level scores of Borusyak, Hull and Jaravel (as the R package ssBartik
  also does). It stays valid with weak instruments and does not regress on the share
  matrix, so it is available when AKM0 is not: on Borusyak, Hull and Jaravel's ADH files
  the share matrix has condition number 1.5e9 and the region-level AKM errors break
  down. With complete shares, no controls and a shock-level constant it equals AKM0
  exactly (tested). `regression_table(..., ci="null")` shows it.
* **Warning when sectors outnumber observations.** AKM and AKM0 regress the shift-share
  variable on the shares; with at least as many (non-collinear) sectors as observations
  that regression fits exactly and their errors are not valid (in a simulation with 400
  sectors and 200 regions the AKM error was about 100 times too large and AKM never
  rejected). `reg_ss` and `ivreg_ss` now warn and add a note, pointing to
  `shock_level_iv`, which has no such limit (Borusyak, Hull and Jaravel, 2022).
* The weak-first-stage note of `shock_level_iv` and the near-singular-shares warning of
  `reg_ss` / `ivreg_ss` now point to the null-imposed set.
* **Paper**: the package is described in Iskakov (2026), arXiv:2612.20221. The README,
  `CITATION.cff` (as `preferred-citation`) and the documentation now cite it.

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
