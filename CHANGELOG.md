# Changelog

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
