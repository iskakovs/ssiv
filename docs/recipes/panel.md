# Region × period panel with incomplete shares

The most common design: regions observed in several periods, shares of employment in
each sector measured before each period, and sector shocks (import growth, demand
shocks) that differ across periods. Typical questions: which controls, which fixed
effects, how to cluster.

## Layout

Give one share column per **sector and period**, and one shock per column: a region's
row in period $t$ has its shares in the period-$t$ columns and zeros elsewhere. Then
each column is one shock, the shock-level regression has one observation per
sector-period, and Rotemberg weights can be summed over periods.

If your shares are in long format (region, period, sector, share), build the matrix with
[`shares_from_long`](../api.md#ssiv.shares_from_long), using a sector-period label as
the "sector":

```python
import pandas as pd
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate()

# the same shares in long format, then back to the wide matrix
long = (
    shares.assign(region=data["region"], period=data["period"])
    .melt(id_vars=["region", "period"], var_name="cell", value_name="share")
    .query("share > 0")
)
wide = ssiv.shares_from_long(
    long, unit=["region", "period"], sector="cell", share="share", data=data
)
wide = wide[shares.columns]
print((wide - shares).abs().max().max())  # 0.0
```

## Controls: the sum of shares, by period

Shares of *manufacturing* employment sum to less than one, and the sum varies across
regions. Shocks also have different means in different periods. Then the instrument
partly measures "how much manufacturing a region has" times "the average shock of the
period", which is not as good as random. Control for the sum of shares **interacted
with period indicators** (BHJ 2025, checklist step 3 and Appendix A.1):

```python
share_sums = ssiv.share_sum(shares, by=data["period"])  # one column per period
data = data.join(share_sums)
controls = ["c", *share_sums.columns]
groups = sectors["group"].to_numpy()  # e.g. 2-digit industries

with_control = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    shares=shares,
    controls=controls,
    absorb="region",
    sector_cluster=groups,
    method=["akm", "akm0"],
)
without = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    shares=shares,
    controls=["c"],
    absorb="region",
    sector_cluster=groups,
    method=["akm", "akm0"],
)
print(f"with the control: {with_control.beta:.3f}, without: {without.beta:.3f}")
```

Without the control `ssiv` warns (`IncompleteSharesWarning`), and in this example the
estimate moves far from the true −0.5. In the Autor–Dorn–Hanson data the same control
moves the estimate for total employment from −0.77 to −0.15.

## Fixed effects

`absorb=` removes fixed effects by alternating projections instead of dummies, which
is fast with thousands of levels. Estimates and standard errors equal those with
dummies. Region fixed effects make the comparison within region over time:

```python
fe = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    shares=shares,
    controls=controls,
    absorb=["region", "period"],
    region_cluster="state",
    sector_cluster=groups,
)
print(fe)
```

With period fixed effects absorbed, the period-specific share sums still matter: the
fixed effects remove the average across regions, the share-sum controls remove the
part proportional to each region's exposure.

## Clustering

Two kinds of correlation matter.

* **Across regions with similar shares.** Conventional clustered errors miss it; AKM
  and the shock-level errors account for it. This is what "exposure-robust" means.
* **Across related shocks.** If shocks of related sectors (same 2-digit industry) are
  correlated, cluster the shocks with `sector_cluster=` — one label per share column.
  In panels, the same sector in different periods usually belongs to the same cluster.

```python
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
print(f"shock-level SE: {sl.se:.3f}; effective number of shocks: {sl.effective_n_shocks:.0f}")
```

## Summary table

```python
print(
    ssiv.regression_table(
        [with_control, fe, sl],
        names=["Region FE", "Two-way FE", "Shock level"],
        se=("region_cluster", "akm"),
    )
)
```

See [tables for papers](tables.md) for LaTeX output.
