# Conventions

* **Small-sample corrections** (`small_sample=`): `"stata"` divides the residual variance
  by $n - p$, uses HC1, and multiplies clustered variances by
  $G/(G-1)\cdot(n-1)/(n-p)$; `"none"` applies none. The defaults follow ShiftShareSE:
  `"stata"` for `reg_ss`, `"none"` for `ivreg_ss`. AKM, AKM0 and shock-level errors never
  use a correction.
* **Absorbed fixed effects** (`absorb=`): removed by weighted alternating projections;
  estimates equal those with dummies. Small-sample corrections count their degrees of
  freedom (exactly for one or two sets of fixed effects, accounting for disconnected
  groups; for more sets, the number of levels minus one per extra set). Fixed effects
  nested in the region clusters are not counted in clustered corrections, as in fixest
  and reghdfe. Controls collinear with the fixed effects are dropped, with a note.
* **AKM**: sector shocks net of controls are estimated by a weighted regression of the
  residualised shift-share variable on the shares. Residual sums are aggregated by sector
  and squared within sector clusters.
* **Collinear shares**: collinear columns are dropped in order, keeping earlier columns,
  with a `CollinearSharesWarning` — the rule of R's `lm`.
* **AKM0** confidence sets come from inverting the test; with weak identification the
  set can be unbounded: the whole line, a ray, or two disjoint rays
  $(-\infty, a] \cup [b, \infty)$. `akm0_set` holds the exact set and the summary and
  tables print it; `ci_low` and `ci_high` give the interval spanning it. (Before 0.4.1 two
  rays were printed as $(-\infty, \infty)$.) Its "standard error" is the length of that
  interval divided by $2z$, as in ShiftShareSE.
* **Null-imposed set at the shock level** (`shock_level_iv`, from 0.4.1): the AKM0
  construction applied to the shock-level scores, in closed form. It is robust to weak
  instruments and needs no regression on the shares. With complete shares, no controls
  and a shock-level constant it equals AKM0 exactly.
* **Shock-level IV**: without shock-level controls, the estimate is numerically identical
  to the location-level one. With incomplete shares, add `share_sum` as a location
  control and set `shock_constant=True`. The reported `s_n` is the average exposure
  $\sum_l e_l s_{ln} / \sum_l e_l$; ssaggregate normalises it to sum to one. The two
  differ by a constant factor and give identical estimates.
* **First-stage F** (`shock_level_iv`): `first_stage_f` is the "SSIV first-stage F" of
  Borusyak, Hull and Jaravel (2022, Table 4): the squared t-statistic of the regression of
  the treatment on the instrument, with the exposure-robust error of its shock-level IV
  representation. `shock_first_stage_f` is the F of the shock-level first stage
  (aggregated treatment on the shocks). Before 0.4.0, `first_stage_f` held the latter.
* **Small-sample corrections at the shock level**: none by default (as in BHJ's tables);
  `small_sample="stata"` in `shock_level_iv` and `balance_shocks` applies Stata's
  `regress` factors, with $K$ counting the treatment (or shock), the constant and the
  shock controls.
* **Nearly singular share matrices**: AKM and AKM0 regress on the shares. With many
  narrowly defined sectors (e.g. 4-digit industries by period) the share matrix can be
  nearly singular; ssiv then warns (condition number above $10^6$), since AKM errors
  become unstable. Shock-level errors and the shock-level null-imposed set do not need
  that regression; on BHJ's ADH files (condition number $1.5 \times 10^9$) use them
  instead of AKM and AKM0. With at least as many sectors as observations the share
  regression fits exactly and AKM/AKM0 are not valid; ssiv warns (from 0.4.1). Exactly collinear
  columns are dropped by R's `lm` rule (tolerance $10^{-7}$).
* **Formulas**: `"y ~ controls | fixed effects | x ~ z"` is translated to the keyword
  arguments; see [Formulas](recipes/formulas.md).
* **Data checks**: `IncompleteSharesWarning` when shares do not sum to a constant and
  their sum is not controlled for (shift-based tools only); `ShareDataWarning` for
  missing shares (those rows are dropped), negative shares, or rows summing above one.
  Shocks are aligned to share columns by label; mismatches raise an error naming the
  missing labels.
* **Shock descriptives** use the importance weights $s_n$. Weighted SDs and percentiles
  follow Stata's conventions for analytic weights.
* **Share instruments**: robust variances of k-class estimators (LIML, Fuller) use the
  k-class transform $(I - \kappa M)x$ in both the bread and the meat of the sandwich. The
  Hansen J statistic is the two-step efficient GMM objective with the weight matrix from
  2SLS residuals (as in Stata's `ivreg2`); it is not computed with more instruments than
  clusters.
* **Rotemberg weights with complete shares**: when the sum of shares is collinear with
  the controls, the weights depend on how the shocks are centred, while the estimate
  does not; `demean_shocks=True` reports the weights for demeaned shocks.
