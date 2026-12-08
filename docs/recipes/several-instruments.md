# Several instruments, interactions and spillovers

`multi_shock_iv` estimates a just-identified IV with several treatments and several
shift-share instruments, which may use different shares, with exposure-robust standard
errors (BHJ 2025, Appendix B.1).

```python
import numpy as np
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate()
share_sums = ssiv.share_sum(shares, by=data["period"])
data = data.join(share_sums)
groups = sectors["group"].to_numpy()
```

## Heterogeneous effects by a regional characteristic

Does the effect differ with a regional characteristic $a_l$ (e.g. initial education)?
Interact the treatment with $a_l$ and instrument it with $a_l z_l$ — itself a
shift-share variable with shares $a_l s_{lk}$ (Appendix A.10):

```python
rng = np.random.default_rng(1)
data["a"] = rng.uniform(size=len(data))
data["xa"] = data["x"] * data["a"]
shares_a = shares.mul(data["a"], axis=0)
share_sums_a = ssiv.share_sum(shares_a, by=data["period"]).add_suffix("_a")
data = data.join(share_sums_a)

m = ssiv.multi_shock_iv(
    data,
    y="y",
    endog=["x", "xa"],
    instruments=[(shares, shocks), (shares_a, shocks)],
    controls=["c", "a", *share_sums.columns, *share_sums_a.columns],
    absorb="region",
    sector_cluster=groups,
)
print(m)
```

Include each instrument's sum of shares (by period) and the characteristic itself
among the controls.

## Spillovers from neighbours

If a region is also affected by its neighbours' exposure,
$z^*_l = \sum_j e_{lj} z_j$, that is a shift-share variable with compound shares
$s^* = e\,s$ and the same shocks (Appendix A.7). For example, with each region's
"neighbours" being the other regions in its state:

```python
same_state = data["state"].to_numpy()[:, None] == data["state"].to_numpy()[None, :]
same_period = data["period"].to_numpy()[:, None] == data["period"].to_numpy()[None, :]
e = (same_state & same_period).astype(float)
np.fill_diagonal(e, 0.0)
e /= e.sum(axis=1, keepdims=True)  # average over neighbours
shares_nb = ssiv.compound_shares(e, shares).set_axis(data.index)
print(np.allclose(ssiv.bartik(shares_nb, shocks), e @ data["z"].to_numpy()))
```

`shares_nb` can then be a second instrument in `multi_shock_iv`, for the neighbours'
treatment.
