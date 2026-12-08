# Tables for papers

`regression_table` puts several results side by side: each coefficient with its
standard errors (one row per kind), the confidence intervals, and model statistics
(observations, sectors, shocks, effective number of shocks, shock-level first-stage F,
overidentification tests). It produces LaTeX (`booktabs`), Markdown, or a DataFrame.
There are no significance stars.

```python
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate()
share_sums = ssiv.share_sum(shares, by=data["period"])
data = data.join(share_sums)
controls = ["c", *share_sums.columns]
groups = sectors["group"].to_numpy()

ols = ssiv.reg_ss(
    data,
    y="y",
    x="x",
    shares=shares,
    controls=controls,
    absorb="region",
    region_cluster="state",
    sector_cluster=groups,
)
iv = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    shares=shares,
    controls=controls,
    absorb="region",
    region_cluster="state",
    sector_cluster=groups,
)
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
tex = ssiv.regression_table(
    [ols, iv, sl],
    names=["OLS", "IV", "Shock-level IV"],
    rename={"x": "Exposure"},
    se=("region_cluster", "akm"),
    format="latex",
    caption="Effect of exposure on the outcome",
    label="tab:main",
)
print(tex)
```

The table needs `\usepackage{booktabs}`. Each result also has `to_latex()` and
`to_markdown()` for a one-column table:

```python
print(iv.to_markdown(se=("ehw", "akm")))
```
