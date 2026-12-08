# Exogenous shares: Rotemberg weights and alternatives

When the argument is that the *shares* are as good as random (for example, historical
industry composition), the Bartik instrument is one of many ways to combine the share
instruments. Goldsmith-Pinkham, Sorkin and Swift (2020) show how to find the shares that
drive the estimate and test them (BHJ 2025, exogenous-shares checklist).

```python
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate(complete=True)
groups = sectors["group"].to_numpy()
```

## Rotemberg weights

```python
rot = ssiv.rotemberg(
    data,
    y="y",
    endog="x",
    shares=shares,
    shocks=shocks,
    controls=["c"],
    absorb="period",
    region_cluster="state",
    demean_shocks=True,
)
print(rot.top(5))
print(rot.summary())
```

`table` has, per share, the weight `alpha`, the just-identified estimate `beta`, the
first-stage and reduced-form coefficients `pi` and `rho`, and the first-stage F. With
shares that sum to one the weights depend on how the shocks are centred, so report them
for demeaned shocks (`demean_shocks=True`).

With one column per sector and period, sum the weights over periods for each sector, as
GPSS do:

```python
by_sector = rot.by(sectors["sector"])
print(by_sector.top(5))
```

## Balance of the influential shares

```python
print(
    ssiv.balance_shares(
        data,
        ["y_lag"],
        shares=shares,
        sectors=rot.top(3).index,
        controls=["c"],
        absorb="period",
        region_cluster="state",
    )
)
```

## Does the way of combining the shares matter?

Under exogenous shares, 2SLS, LIML and Fuller with all shares as instruments estimate
the same parameter as the Bartik IV when effects are homogeneous. With many shares 2SLS
is biased toward OLS; LIML and Fuller are not. The overidentification tests are in
`attrs`:

```python
comp = ssiv.compare_share_estimators(
    data,
    y="y",
    endog="x",
    shares=shares,
    shocks=shocks,
    controls=["c"],
    absorb="period",
)
print(comp)
print(comp.attrs["sargan_p"], comp.attrs["notes"])
```

The plots (estimates against first-stage F, and the "visual IV") are in the
[plots notebook](../notebooks/plots.ipynb).
