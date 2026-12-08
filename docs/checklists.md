# The checklists

Borusyak, Hull and Jaravel (2025), "A Practical Guide to Shift-Share Instruments"
(*Journal of Economic Perspectives* 39(1)), distinguish two ways a shift-share
instrument can be valid, each with its own checklist. Decide first which one your
design relies on: **many as-good-as-random shocks**, or **exogenous shares**.

## Exogenous shocks

| Step | What to do | `ssiv` |
|---|---|---|
| 1 | Describe the idealised experiment: which shocks are as good as random? | — |
| 2 | Control for shock-level confounders $q_k$ through $\sum_k s_{lk} q_k$ | [`share_aggregate`](api.md#ssiv.share_aggregate); `shock_controls=` in [`shock_level_iv`](api.md#ssiv.shock_level_iv) |
| 3 | With incomplete shares, control for their sum (interacted with periods in panels) | [`share_sum(shares, by=period)`](api.md#ssiv.share_sum); `IncompleteSharesWarning` when missing |
| 4 | Use lagged shares | — (a data choice) |
| 5 | Describe the shocks: importance weights, effective number of shocks and clusters | [`shock_summary`](api.md#ssiv.shock_summary) |
| 6 | Balance tests: shocks against sector characteristics; the instrument against pre-period outcomes | [`balance_shocks`](api.md#ssiv.balance_shocks), [`balance_units`](api.md#ssiv.balance_units) |
| 7 | Exposure-robust standard errors and first-stage F from the shock-level regression | [`shock_level_iv`](api.md#ssiv.shock_level_iv), [`ivreg_ss`](api.md#ssiv.ivreg_ss) (AKM/AKM0) |

Related appendices: several instruments, interactions and spillovers (A.9, A.10, B.1)
→ [`multi_shock_iv`](api.md#ssiv.multi_shock_iv); which regions and shocks carry the
estimate under heterogeneous effects (A.2) →
[`heterogeneity_weights`](api.md#ssiv.heterogeneity_weights).

Recipes: [panel with incomplete shares](recipes/panel.md),
[balance and diagnostics](recipes/exogenous-shocks.md).

## Exogenous shares

| Step | What to do | `ssiv` |
|---|---|---|
| 1 | Shares tailored to the question, from before the shocks | — |
| 2 | Controls for confounders of the shares | `controls=`, `absorb=` |
| 3 | Find the shares that drive the estimate: Rotemberg weights, summed over periods | [`rotemberg`](api.md#ssiv.rotemberg), `RotembergResult.by` |
| 4 | Balance tests for the influential shares | [`balance_shares`](api.md#ssiv.balance_shares) |
| 5 | Sensitivity to how the shares are combined: per-share estimates, visual IV, 2SLS/LIML/Fuller, overidentification tests | `RotembergResult.visual_iv`, `.plot`, [`share_iv`](api.md#ssiv.share_iv), [`compare_share_estimators`](api.md#ssiv.compare_share_estimators) |

Related: leave-one-out national growth rates (A.12) →
[`bartik_leave_out`](api.md#ssiv.bartik_leave_out).

Recipe: [Rotemberg weights and alternatives](recipes/exogenous-shares.md); the
[plots notebook](notebooks/plots.ipynb).

## Building the instrument

| Appendix | Issue | `ssiv` |
|---|---|---|
| A.5 | "Apportioning" instruments are shift-shares with other shares and shocks | [`from_levels`](api.md#ssiv.from_levels) |
| A.7 | Shift-share averages of shift-share variables (spatial spillovers) | [`compound_shares`](api.md#ssiv.compound_shares) |
| A.8 | Logs and other nonlinear transformations need recentring | [`recenter`](api.md#ssiv.recenter) |

Recipe: [building instruments](recipes/building.md).
