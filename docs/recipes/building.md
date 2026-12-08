# Building instruments

```python
import numpy as np
import pandas as pd
import ssiv

rng = np.random.default_rng(0)
regions = [f"r{i}" for i in range(200)]
industries = [f"i{k}" for k in range(30)]
emp0 = pd.DataFrame(rng.gamma(0.5, 100, size=(200, 30)), index=regions, columns=industries)
emp1 = emp0 * rng.lognormal(0.0, 0.2, size=(1, 30)) * rng.lognormal(0.0, 0.05, size=emp0.shape)
```

## Bartik with leave-one-out growth rates

The classic Bartik instrument predicts local employment growth from national industry
growth. Leaving out the region itself (or its whole state) removes the mechanical
correlation with local shocks (BHJ 2025, Appendix A.12):

```python
z_loo = ssiv.bartik_leave_out(emp0, emp1)
states = np.repeat(np.arange(20), 10)
z_lso = ssiv.bartik_leave_out(emp0, emp1, groups=states)  # leave the state out
print(pd.DataFrame({"leave-one-out": z_loo, "leave-state-out": z_lso}).describe().round(3))
```

The shocks then vary by region, so this is not a shift-share variable in the strict
sense: use it under the exogenous-shares view.

## "Apportioning" instruments

Instruments that allocate a national change to regions by their share of the
industry, $z_l = \sum_k (X_{lk}/X_k)\,\Delta X_k / X_l$, are shift-shares with shares
$X_{lk}/X_l$ and shocks $\Delta X_k/X_k$ (Appendix A.5). Controls, Rotemberg weights and
shock-level inference should use that representation:

```python
national_change = (emp1 - emp0).sum()
rewritten = ssiv.from_levels(emp0, national_change)
z_app = (emp0.div(emp0.sum(), axis=1) * national_change).sum(axis=1) / emp0.sum(axis=1)
print(np.allclose(ssiv.bartik(rewritten.shares, rewritten.shocks), z_app))
```

## Logs and other nonlinear transformations

$\log z_l$, or a dummy for highly exposed regions, is not exogenous even when the shocks
are: its expected value differs across regions. Borusyak and Hull (2023) recentre it by
its expectation over counterfactual shock draws — here, permutations of the observed
shocks (Appendix A.8):

```python
shares = rewritten.shares
g = rewritten.shocks
log_z = lambda shocks: np.log1p(shares.to_numpy() @ shocks)  # noqa: E731
rc = ssiv.recenter(log_z, g.to_numpy(), n_draws=500, seed=1)
print(rc.head())
```

Use `rc["recentered"]` as the instrument, or keep `rc["instrument"]` and control for
`rc["expected"]`. Permuting all shocks assumes any shock could have hit any industry;
use `strata=` to permute only within groups (e.g. within periods) if that is the
relevant experiment.
