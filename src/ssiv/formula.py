"""Formulas in the style of fixest and pyfixest.

``"y ~ c1 + C(state) | region + year | x ~ z"`` reads: outcome ``y``; controls
``c1`` and dummies for ``state``; fixed effects for ``region`` and ``year``
(absorbed); treatment ``x`` instrumented by ``z``. The fixed-effects and IV
parts are optional. Supported terms are column names, ``C(var)`` or ``i(var)``
for categorical controls, ``0`` or ``-1`` to drop the intercept, and
``a^b`` in the fixed-effects part for interacted fixed effects (e.g.
``region^year``). Anything else (``log(x)``, ``a:b``, ``a*b``) is not
parsed: create the column in the data first.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

_EXAMPLE = {
    "reg": "y ~ x + c1 | region",
    "iv": "y ~ c1 | region | x ~ z",
    "shocks": "y ~ c1 | region | x ~ z",
    "multi": "y ~ c1 | region | x1 + x2 ~ 1",
}
_NAME = re.compile(r"^[A-Za-z_.][A-Za-z0-9_.]*$")
_CAT = re.compile(r"^(?:C|i)\(\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*\)$")


@dataclass
class Formula:
    """A parsed formula."""

    y: str
    terms: list[str] = field(default_factory=list)  # in order, categoricals included
    categorical: list[str] = field(default_factory=list)
    intercept: bool = True
    absorb: list = field(default_factory=list)  # names, or tuples for a^b
    endog: list[str] = field(default_factory=list)
    instruments: list[str] = field(default_factory=list)
    has_iv: bool = False


def _split_terms(text: str, where: str) -> list[str]:
    return [t.strip() for t in text.split("+") if t.strip()]


def _check_name(t: str, where: str) -> str:
    if not _NAME.match(t):
        raise ValueError(
            f"unsupported term '{t}' in the {where} of the formula; formulas take column "
            "names, C(var) or i(var), 0 or -1, and a^b for fixed effects. Create the "
            "variable as a column of the data first"
        )
    return t


def parse(formula: str) -> Formula:
    """Parse ``"y ~ controls | fixed effects | endogenous ~ instruments"``."""
    if not isinstance(formula, str) or "~" not in formula:
        raise ValueError("a formula looks like 'y ~ x + controls | fixed effects | endog ~ z'")
    parts = [p.strip() for p in formula.split("|")]
    head = parts[0]
    if head.count("~") != 1:
        raise ValueError("the first part of the formula must be 'outcome ~ regressors'")
    lhs, rhs = (s.strip() for s in head.split("~"))
    f = Formula(y=_check_name(lhs, "outcome"))
    rhs_terms = rhs
    if re.search(r"(^|\s|\+)-\s*1\b", rhs_terms):
        f.intercept = False
        rhs_terms = re.sub(r"(^|\s|\+)-\s*1\b", " ", rhs_terms)
    for t in _split_terms(rhs_terms, "regressors"):
        if t == "1":
            continue
        if t == "0":
            f.intercept = False
            continue
        m = _CAT.match(t)
        if m:
            f.terms.append(m.group(1))
            f.categorical.append(m.group(1))
        else:
            f.terms.append(_check_name(t, "regressors"))
    rest = parts[1:]
    if len(rest) > 2:
        raise ValueError("a formula has at most three parts separated by '|'")
    for j, p in enumerate(rest):
        if "~" in p:
            if j != len(rest) - 1:
                raise ValueError("the IV part ('endog ~ instruments') must come last")
            left, right = (s.strip() for s in p.split("~", 1))
            f.has_iv = True
            f.endog = [_check_name(t, "IV part") for t in _split_terms(left, "IV part")]
            f.instruments = [
                _check_name(t, "IV part") for t in _split_terms(right, "IV part") if t != "1"
            ]
            if not f.endog:
                raise ValueError("the IV part needs at least one endogenous variable")
        else:
            if f.absorb:
                raise ValueError("only one fixed-effects part is allowed")
            for t in _split_terms(p, "fixed effects"):
                if t == "0":
                    continue
                if "^" in t:
                    f.absorb.append(
                        tuple(_check_name(s.strip(), "fixed effects") for s in t.split("^"))
                    )
                else:
                    f.absorb.append(_check_name(t, "fixed effects"))
    return f


def _fe_column(data: pd.DataFrame, spec):
    if isinstance(spec, str):
        return spec
    cols = list(spec)
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise KeyError(f"fixed-effect column(s) {missing} not found in data")
    codes = data.groupby(cols, sort=False, dropna=False).ngroup().astype(float)
    return codes.where(data[cols].notna().all(axis=1)).to_numpy()


def resolve(data, formula, kind: str, **given):
    """Turn a formula into the keyword arguments of an estimator.

    ``kind``: ``"reg"`` (``y ~ x + controls``), ``"iv"`` (one endogenous variable
    and one instrument), ``"shocks"`` (one endogenous variable; the instrument
    is built from shares and shocks, so a named instrument is only checked) or
    ``"multi"`` (several endogenous variables). Returns ``(data, kwargs,
    instrument_name)``.
    """
    if isinstance(data, str) and isinstance(formula, pd.DataFrame):
        data, formula = formula, data
    if formula is None:
        need = {"reg": ("y", "x"), "iv": ("y", "endog", "instrument")}.get(kind, ("y", "endog"))
        missing = [k for k in need if given.get(k) is None]
        if missing:
            args = ", ".join(f"{k}=" for k in missing)
            raise TypeError(f"give {args} or a formula such as {_EXAMPLE[kind]!r}")
        return data, given, None
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    clash = [k for k in ("y", "x", "endog", "instrument", "controls", "categorical", "absorb")
             if given.get(k) is not None]  # fmt: skip
    if clash:
        raise TypeError(f"give either a formula or {clash}, not both")
    f = parse(formula)
    used = [f.y, *f.terms, *f.endog, *f.instruments]
    used += [a for a in f.absorb if isinstance(a, str)]
    missing = [c for c in dict.fromkeys(used) if c not in data.columns]
    if missing and kind in ("shocks", "multi"):
        missing = [c for c in missing if c not in f.instruments]
    if missing:
        raise KeyError(f"column(s) {missing} in the formula not found in data")
    out = dict(given)
    out["y"] = f.y
    out["intercept"] = bool(given.get("intercept", True)) and f.intercept
    out["absorb"] = [_fe_column(data, a) for a in f.absorb] or None
    terms = list(f.terms)
    instrument_name = None
    if kind == "reg":
        if f.has_iv:
            raise ValueError("reg_ss takes 'y ~ x + controls | fixed effects' (no IV part)")
        if not terms or terms[0] in f.categorical:
            raise ValueError("in reg_ss formulas the first regressor is the shift-share variable")
        out["x"], terms = terms[0], terms[1:]
    else:
        if not f.has_iv:
            raise ValueError("this estimator needs an IV part: '... | endog ~ instrument'")
        if kind == "multi":
            out["endog"] = list(f.endog)
        else:
            if len(f.endog) != 1:
                raise ValueError("this estimator takes one endogenous variable")
            out["endog"] = f.endog[0]
        if kind == "iv":
            if len(f.instruments) != 1:
                raise ValueError("ivreg_ss takes one shift-share instrument: '| x ~ z'")
            out["instrument"] = f.instruments[0]
        elif kind == "shocks" and f.instruments:
            if len(f.instruments) > 1:
                raise ValueError("the instrument is built from shares and shocks; name at most one")
            instrument_name = f.instruments[0]
    out["controls"] = terms or None
    out["categorical"] = [c for c in f.categorical if c in terms] or None
    return data, out, instrument_name


def check_instrument(data: pd.DataFrame, name: str | None, shares, shocks) -> None:
    """Warn if a named instrument column differs from ``shares @ shocks``."""
    if name is None or name not in data.columns:
        return
    from ._design import _shares_frame, external_stacklevel
    from .instrument import align_shocks

    sh = _shares_frame(shares, data)
    z = sh.to_numpy(float) @ align_shocks(sh, shocks)
    col = data[name].to_numpy(float)
    ok = ~np.isnan(col) & ~np.isnan(z)
    scale = max(float(np.max(np.abs(z[ok]))) if ok.any() else 0.0, 1e-12)
    gap = float(np.max(np.abs(col[ok] - z[ok]))) if ok.any() else 0.0
    if gap > 1e-6 * scale:
        warnings.warn(
            f"column '{name}' differs from shares @ shocks (largest gap {gap:.3g}); this "
            "estimator builds the instrument from shares and shocks, so check that they match "
            "the instrument you meant",
            UserWarning,
            stacklevel=external_stacklevel(),
        )
