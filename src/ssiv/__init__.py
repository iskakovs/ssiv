"""ssiv: shift-share (Bartik) instrumental variables in Python.

Estimation and inference

* :func:`reg_ss`, :func:`ivreg_ss` - OLS and IV with a shift-share variable and
  AKM / AKM0 exposure-robust inference (Adão, Kolesár and Morales, 2019).
* :func:`aggregate`, :func:`shock_level_iv` - shock-level estimation
  (Borusyak, Hull and Jaravel, 2022).
* :func:`multi_shock_iv` - several shift-share instruments with different
  shares, exposure-robust (Borusyak, Hull and Jaravel, 2025, Appendix B.1).

Exogenous shocks: diagnostics

* :func:`shock_summary`, :func:`balance_shocks`, :func:`balance_units`,
  :func:`heterogeneity_weights`.

Exogenous shares: diagnostics and estimators

* :func:`rotemberg` - Rotemberg weights with per-share first stages
  (Goldsmith-Pinkham, Sorkin and Swift, 2020).
* :func:`share_iv`, :func:`compare_share_estimators`, :func:`balance_shares`.

Reporting

* :func:`regression_table` - several results side by side, as LaTeX or Markdown.

Building instruments

* :func:`shares_from_long`, :func:`bartik`, :func:`share_sum`, :func:`share_aggregate`,
  :func:`from_levels`, :func:`bartik_leave_out`, :func:`compound_shares`,
  :func:`recenter`, :func:`recover_shocks`.
"""

from . import datasets
from ._design import IncompleteSharesWarning, ShareDataWarning
from ._version import __version__
from .diagnostics import (
    HeterogeneityWeights,
    ShockSummary,
    balance_shocks,
    balance_units,
    heterogeneity_weights,
    shock_summary,
)
from .inference import (
    METHODS,
    CollinearSharesWarning,
    ShiftShareResult,
    ivreg_ss,
    reg_ss,
)
from .instrument import (
    SharesAndShocks,
    bartik,
    bartik_leave_out,
    compound_shares,
    from_levels,
    recenter,
    recover_shocks,
    share_aggregate,
    share_sum,
    shares_from_long,
)
from .multi import MultiShockResult, ShiftShare, multi_shock_iv
from .rotemberg import RotembergResult, rotemberg
from .shareiv import ShareIVResult, balance_shares, compare_share_estimators, share_iv
from .shocklevel import ShockLevelResult, aggregate, shock_level_iv
from .tables import regression_table

__all__ = [
    "METHODS",
    "CollinearSharesWarning",
    "HeterogeneityWeights",
    "IncompleteSharesWarning",
    "MultiShockResult",
    "RotembergResult",
    "ShareIVResult",
    "ShareDataWarning",
    "SharesAndShocks",
    "ShiftShare",
    "ShiftShareResult",
    "ShockLevelResult",
    "ShockSummary",
    "__version__",
    "aggregate",
    "balance_shares",
    "balance_shocks",
    "balance_units",
    "bartik",
    "bartik_leave_out",
    "compare_share_estimators",
    "compound_shares",
    "datasets",
    "from_levels",
    "heterogeneity_weights",
    "ivreg_ss",
    "multi_shock_iv",
    "recenter",
    "recover_shocks",
    "reg_ss",
    "regression_table",
    "rotemberg",
    "share_aggregate",
    "share_iv",
    "share_sum",
    "shares_from_long",
    "shock_level_iv",
    "shock_summary",
]
