# Validation

`ssiv` is tested against four independent published sources, all on the
Autor, Dorn and Hanson (2013) data. The data are not bundled; scripts download them, and
the validation runs on every change in continuous integration.

## ShiftShareSE (AKM and AKM0)

The published output of the R package
[ShiftShareSE](https://github.com/kolesarm/ShiftShareSE) (Adão, Kolesár and Morales):
first stage, reduced form and IV under all five inference methods. Every estimate,
standard error and confidence bound matches to the 7 printed digits.

| IV: effect of import exposure on employment | ShiftShareSE (R) | ssiv |
|---|---|---|
| Estimate | −0.7742267 | −0.7742267 |
| EHW s.e. | 0.1647892 | 0.1647892 |
| AKM s.e. | 0.2403730 | 0.2403730 |
| AKM0 95% CI | [−1.6903240, −0.3893132] | [−1.6903240, −0.3893132] |

## Goldsmith-Pinkham, Sorkin and Swift (Rotemberg weights)

The authors' replication files ([bartik-weight](https://github.com/paulgp/bartik-weight)):
the rows printed by their R function `bw()`, and panels A, C, D and E of their summary
table, to the 3 printed decimals.

| Top Rotemberg-weight industries (summed over years) | α (GPSS) | α (ssiv) | β (GPSS) | β (ssiv) |
|---|---|---|---|---|
| Electronic computers | 0.183 | 0.183 | −0.619 | −0.619 |
| Games and toys | 0.138 | 0.138 | −0.126 | −0.126 |
| Household audio and video | 0.085 | 0.085 | 0.174 | 0.174 |
| Telephone apparatus | 0.066 | 0.066 | −0.315 | −0.315 |
| Computer peripherals | 0.060 | 0.060 | −0.303 | −0.303 |

## Borusyak, Hull and Jaravel (shock-level estimation)

The worked examples of `ssaggregate`
([R port](https://github.com/kylebutts/ssaggregate)) with BHJ's shocks: exposure-weighted
aggregates, shock-level IV with period effects, a clustered subsample, the reduced form
and a shock-level balance test. fixest's small-sample factors are applied to ssiv's
uncorrected errors for the comparison.

| Shock-level regression | ssaggregate + fixest (R) | ssiv |
|---|---|---|
| IV estimate | −0.2977470 | −0.2977470 |
| IV s.e. (robust) | 0.093369 | 0.093369 |
| IV, g < 45, estimate | −0.4341225 | −0.4341225 |
| IV, g < 45, s.e. (clustered by SIC3) | 0.13941964 | 0.13941964 |
| Reduced form estimate | −0.1927562 | −0.1927562 |
| Balance: routine-share coefficient | −0.002129647 | −0.002129647 |

## Borusyak, Hull and Jaravel (2022), Tables 1, 3 and 4

The empirical tables of "Quasi-Experimental Shift-Share Research Designs" (*Review of
Economic Studies* 89(1)), on BHJ's ADH data: every printed number of Table 1 (shock
summary statistics), Table 3 (industry- and region-level balance) and Table 4 (seven
shift-share IV specifications with SEs and first-stage F) is reproduced to its printed
precision.

| Table 4 | (1) | (2) | (3) | (4) | (5) | (6) | (7) |
|---|---|---|---|---|---|---|---|
| Coefficient (published = ssiv) | −0.596 | −0.489 | −0.267 | −0.314 | −0.310 | −0.290 | −0.432 |
| Exposure-robust SE | 0.114 | 0.100 | 0.099 | 0.107 | 0.134 | 0.129 | 0.205 |
| SSIV first-stage F | 185.6 | 166.7 | 123.6 | 272.4 | 64.6 | 63.3 | 27.6 |

| Table 1 (manufacturing shocks) | Published | ssiv |
|---|---|---|
| Mean / SD / IQR | 7.37 / 20.92 / 6.61 | 7.37 / 20.92 / 6.61 |
| Effective sample size: industry-periods / SIC3 groups | 191.6 / 58.4 | 191.6 / 58.4 |
| Largest weight: industry-period / SIC3 group | 0.035 / 0.066 | 0.035 / 0.066 |

Conventions that this pins down: the "SSIV first-stage F" is the squared t-statistic of
the location-level first stage, estimated by its shock-level IV representation
(`ShockLevelResult.first_stage_f`); weighted SDs and percentiles follow Stata's analytic
weights; the industry-level balance tests use Stata's `regress` small-sample correction
(`balance_shocks(..., small_sample="stata")`); column 7 (industry fixed effects) applies
the usual cluster correction, not counting the fixed effects nested in SIC3; column 4's F
computes to 272.349 against a printed 272.4.

## Other checks

* Exact identities: Rotemberg weights reproduce the Bartik estimate and the visual-IV
  slope equals it; the shock-level estimate equals the location-level one; with one
  instrument `multi_shock_iv` equals `shock_level_iv`, and with several it gives the
  location-level IV estimate; absorbed fixed effects give the same results as dummies;
  AKM0 intervals invert the AKM0 test.
* Cross-checks against [linearmodels](https://github.com/bashtage/linearmodels): 2SLS
  estimates and robust or clustered errors, LIML/Fuller estimates and κ, Hansen J.
* A Monte Carlo check: with errors correlated through common sector exposure, intervals
  from `multi_shock_iv` cover the true values.

## Run it yourself

```bash
bash scripts/fetch_adh.sh adh_data      # needs R (reads .rda files)
bash scripts/fetch_gpss.sh gpss_data    # needs R
bash scripts/fetch_bhj.sh bhj_data
SSIV_ADH_DIR=adh_data SSIV_GPSS_DIR=gpss_data SSIV_BHJ_DIR=bhj_data pytest
# BHJ (2022) tables: tests/test_bhj2022_tables.py (uses bhj_data)
```
