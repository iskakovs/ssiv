# ssiv

**Shift-share (Bartik) instrumental variables in Python.**

`ssiv` estimates regressions with shift-share variables and instruments
$z_l = \sum_k s_{lk} g_k$ — local exposure shares $s_{lk}$ combined with sector-level
shocks $g_k$ — with the inference and diagnostics developed in recent econometrics:

* **exposure-robust inference** (AKM / AKM0, Adão, Kolesár and Morales, 2019), valid
  when regions with similar sector mixes have correlated errors;
* **shock-level estimation** (Borusyak, Hull and Jaravel, 2022), which treats the shocks
  as the experiment;
* **Rotemberg weights** (Goldsmith-Pinkham, Sorkin and Swift, 2020), which show which
  shares drive an estimate when the shares are the experiment;
* both **checklists** of Borusyak, Hull and Jaravel's (2025) *practical guide*, step by
  step ([The checklists](checklists.md)).

Results are validated against the published output of the R package ShiftShareSE, the
replication files of Goldsmith-Pinkham, Sorkin and Swift, the worked examples of
Borusyak, Hull and Jaravel's `ssaggregate`, and the empirical tables of Borusyak, Hull and
Jaravel (2022) ([Validation](validation.md)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iskakovs/ssiv/blob/main/docs/notebooks/plots.ipynb)
Try it in the browser: the [plots notebook](notebooks/plots.ipynb) runs on Colab with
nothing to install.

## Install

```bash
pip install ssiv            # numpy and pandas only
pip install "ssiv[plot]"    # adds matplotlib for the plots
```

## A first example

`ssiv.datasets.simulate()` builds a region × period panel with a known effect
($\beta = -0.5$): one share column per sector and period, shocks that differ across
periods, and shares that sum to less than one.

```python
import ssiv

data, shares, shocks, sectors = ssiv.datasets.simulate()

# shares sum to less than one: control for their sum, by period
share_sums = ssiv.share_sum(shares, by=data["period"])
data = data.join(share_sums)
controls = ["c", *share_sums.columns]

res = ssiv.ivreg_ss(
    data,
    y="y",
    endog="x",
    instrument="z",
    shares=shares,
    controls=controls,
    absorb="region",  # region fixed effects
    region_cluster="state",
    sector_cluster=sectors["group"].to_numpy(),  # shocks correlated within groups
)
print(res)
```

The same model as a formula, in fixest/pyfixest syntax
([Formulas](recipes/formulas.md)):

```python
res = ssiv.ivreg_ss(
    data,
    "y ~ c + share_sum_1 + share_sum_2 | region | x ~ z",
    shares=shares,
    region_cluster="state",
    sector_cluster=sectors["group"].to_numpy(),
)
```

The table reports the estimate with five kinds of inference: homoskedastic,
heteroskedasticity-robust, clustered by state, AKM, and the AKM0 confidence set, which
stays valid when the instrument is weak. The same estimate from the shock-level
regression, with its diagnostics:

```python
sl = ssiv.shock_level_iv(
    data,
    y="y",
    endog="x",
    shares=shares,
    shocks=shocks,
    controls=controls,
    absorb="region",
    sector_cluster=sectors["group"].to_numpy(),
)
print(sl)
```

Next: [the checklists](checklists.md), or a [recipe](recipes/panel.md) close to your
design.

## Citing ssiv

If you use `ssiv` in research, please cite the paper that describes it, together with the
papers whose methods you use:

> Iskakov, S. (2026). ssiv: Shift-Share Instrumental Variables in Python. arXiv:2612.20221.
> <https://arxiv.org/abs/2612.20221>

The paper also reports the validation against published results and runs both checklists
of Borusyak, Hull and Jaravel's practical guide on the Autor, Dorn and Hanson (2013) data.
To cite the exact version of the code, add its Zenodo DOI
([10.5281/zenodo.24291795](https://doi.org/10.5281/zenodo.24291795) for the latest).
