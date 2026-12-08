# Exogenous shocks: balance and diagnostics

When identification comes from many as-good-as-random shocks, the shocks are the
observations of the experiment. Three checks follow (BHJ 2025, checklist steps 5–7).

```python
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate()
share_sums = ssiv.share_sum(shares, by=data["period"])
data = data.join(share_sums)
controls = ["c", *share_sums.columns]
groups = sectors["group"].to_numpy()
```

## How many shocks, effectively?

Each shock carries an importance weight proportional to the average exposure to it.
If a few shocks carry most of the weight, the experiment is small whatever the number of
regions. The effective number of shocks is $1/\sum_k w_k^2$; also report it for shock
clusters:

```python
summary = ssiv.shock_summary(shares, shocks, sector_cluster=groups)
print(summary)
```

With period-specific shocks, look at the shocks net of period means too
(`shock_controls=` takes any sector-level controls):

```python
period_dummy = (sectors["period"] == 2).astype(float)
print(ssiv.shock_summary(shares, shocks, shock_controls=period_dummy).stats[["sd", "sd_resid"]])
```

## Balance at the shock level

Shocks should not be predicted by sector characteristics measured before them:

```python
balance = ssiv.balance_shocks(
    shares, shocks, sectors[["pre_growth"]], shock_controls=period_dummy, sector_cluster=groups
)
print(balance)
```

## Balance and pre-trends at the regional level

The instrument should not predict pre-period outcomes or predetermined characteristics,
conditional on the controls. `balance_units` uses exposure-robust standard errors from
the equivalent shock-level regression:

```python
print(
    ssiv.balance_units(
        data,
        ["y_lag"],
        shares=shares,
        shocks=shocks,
        controls=controls,
        absorb="period",
        sector_cluster=groups,
    )
)
```

## Who carries the estimate?

Under heterogeneous effects the IV estimate is a weighted average of region- and
shock-specific effects. The implied weights show whose effects you are estimating
(BHJ 2025, Appendix A.2):

```python
hw = ssiv.heterogeneity_weights(shares)
print(hw.units.sort_values(ascending=False).head())
print(hw.shocks.sort_values(ascending=False).head())
```
