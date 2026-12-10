# Formulas

Every estimator also takes a formula in the syntax of fixest and pyfixest, instead of
`y=`, `x=`/`endog=`, `instrument=`, `controls=`, `categorical=` and `absorb=`:

```text
outcome ~ controls | fixed effects | endogenous ~ instrument
```

```python
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate()
data = data.join(ssiv.share_sum(shares, by=data["period"]))
groups = sectors["group"].to_numpy()

iv = ssiv.ivreg_ss(
    data,
    "y ~ c + share_sum_1 + share_sum_2 | region + period | x ~ z",
    shares=shares,
    region_cluster="state",
    sector_cluster=groups,
)
print(iv)
```

The same model with keywords:

```python
same = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    controls=["c", "share_sum_1", "share_sum_2"],
    absorb=["region", "period"],
    shares=shares,
    region_cluster="state",
    sector_cluster=groups,
)
print(abs(iv.beta - same.beta) < 1e-12)
```

## What a formula can contain

| Part | Term | Meaning |
|---|---|---|
| first | `c1 + c2` | controls (columns of the data) |
| first | `C(state)` or `i(state)` | dummies for a categorical control |
| first | `0` or `- 1` | no intercept |
| fixed effects | `region + year` | absorbed fixed effects |
| fixed effects | `region^year` | interacted fixed effects (one per region-year pair) |
| IV | `x ~ z` | treatment `x`, instrument `z` |
| IV | `x1 + x2 ~ 1` | several treatments (`multi_shock_iv`) |

Transformations such as `log(x)` or `a:b` are not parsed: create the column first. The
formula may come first and the data second, as in pyfixest:
`ssiv.ivreg_ss("y ~ c | region | x ~ z", data, shares=shares)`.

## Which estimator reads what

* `reg_ss`: `y ~ x + controls | fixed effects` — the **first regressor** is the
  shift-share variable.
* `ivreg_ss`: `y ~ controls | fixed effects | x ~ z` — `z` is the shift-share
  instrument column.
* `shock_level_iv`, `rotemberg`, `compare_share_estimators`: the instrument is built from
  `shares` and `shocks`. If the IV part names a column (`x ~ z`), ssiv checks that it
  equals `shares @ shocks` and warns if not — a quick check that shares, shocks and the
  instrument you computed agree. Write `x ~ 1` to skip the check.
* `share_iv`: the instruments are the shares: `y ~ controls | fixed effects | x ~ 1`.
* `multi_shock_iv`: `y ~ controls | fixed effects | x1 + x2 ~ 1`, with the shift-share
  instruments in `instruments=`.

```python
sl = ssiv.shock_level_iv(
    data,
    "y ~ c + share_sum_1 + share_sum_2 | region | x ~ z",
    shares=shares,
    shocks=shocks,
    sector_cluster=groups,
)
rot = ssiv.rotemberg(data, "y ~ c | period | x ~ z", shares=shares, shocks=shocks)
print(round(sl.beta, 3), round(rot.beta_bartik, 3))
```
