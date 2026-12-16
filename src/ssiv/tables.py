"""Regression tables for papers: several models side by side, as LaTeX or Markdown.

Shift-share results are reported with several kinds of standard errors at once
(conventional and exposure-robust), the weak-instrument-robust AKM0 interval,
and shock-level diagnostics. :func:`regression_table` lays them out in one
table; each result also has ``to_latex()`` and ``to_markdown()``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import pandas as pd

_SE_LABELS = {
    "homosk": "Homoskedastic",
    "ehw": "Robust (EHW)",
    "region_cluster": "Clustered",
    "akm": "AKM",
    "shock": "Exposure-robust (shock level)",
    "robust": "Robust",
}


def _cells(res, se_methods: Sequence[str], ci_method: str | None) -> dict:
    """Coefficients, standard errors, intervals and statistics of one result."""
    from .inference import ShiftShareResult
    from .multi import MultiShockResult
    from .shareiv import ShareIVResult
    from .shocklevel import ShockLevelResult

    lvl = int(round((1 - getattr(res, "alpha", 0.05)) * 100))
    if isinstance(res, ShiftShareResult):
        ses = [(m, float(res.table.at[m, "se"])) for m in se_methods if m in res.table.index]
        ci = []
        if ci_method and ci_method in res.table.index:
            lo, hi = res.table.loc[ci_method, ["ci_low", "ci_high"]]
            pieces = res.akm0_set if ci_method == "akm0" else None
            ci = [(f"{lvl}% CI ({ci_method.upper()})", lo, hi, pieces)]
        stats = [("Observations", res.n), ("Sectors", res.n_sectors)]
        return {"coefs": [(res.regressor, res.beta, ses)], "ci": ci, "stats": stats}
    if isinstance(res, ShockLevelResult):
        name = res.name or "x"
        stats = [
            ("Observations", res.n_obs),
            ("Shocks", res.n_shocks),
            ("Effective shocks", res.effective_n_shocks),
            ("First-stage F (shock level)", res.first_stage_f),
        ]
        if ci_method == "null":
            ci = [(f"{lvl}% CI (null imposed)", res.null_ci_low, res.null_ci_high, res.null_set)]
        else:
            ci = [(f"{lvl}% CI (shock level)", res.ci_low, res.ci_high)] if ci_method else []
        return {"coefs": [(name, res.beta, [("shock", res.se)])], "ci": ci, "stats": stats}
    if isinstance(res, MultiShockResult):
        coefs = [(v, float(res.beta[v]), [("shock", float(res.se[v]))]) for v in res.beta.index]
        stats = [("Observations", res.n), ("Shocks", res.n_shocks)]
        return {"coefs": coefs, "ci": [], "stats": stats}
    if isinstance(res, ShareIVResult):
        name = res.name or "x"
        stats = [
            ("Observations", res.n),
            ("Share instruments", res.n_instruments),
            ("First-stage F", res.first_stage_f),
            ("Hansen J p-value", res.hansen_j_p),
        ]
        ci = [(f"{lvl}% CI", res.ci_low, res.ci_high)] if ci_method else []
        return {"coefs": [(name, res.beta, [("robust", res.se)])], "ci": ci, "stats": stats}
    raise TypeError(f"cannot tabulate {type(res).__name__}")


def _num(v, digits: int) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer() and abs(v) >= 1e3):
        return f"{int(v):,}"
    if isinstance(v, float) and math.isinf(v):
        return "\u221e" if v > 0 else "-\u221e"
    return f"{v:.{digits}f}"


def regression_table(
    models: Sequence,
    *,
    se: Sequence[str] = ("ehw", "region_cluster", "akm"),
    ci: str | None = "akm0",
    names: Sequence[str] | None = None,
    rename: dict | None = None,
    digits: int = 3,
    format: Literal["markdown", "latex", "frame"] = "markdown",
    caption: str | None = None,
    label: str | None = None,
) -> str | pd.DataFrame:
    """Several shift-share results side by side.

    Each coefficient is followed by its standard errors, one row per kind,
    then the confidence intervals and the statistics of each model
    (observations, sectors, shocks, effective number of shocks, shock-level
    first-stage F, overidentification test). No significance stars: report
    the standard errors and intervals.

    Parameters
    ----------
    models:
        Results of :func:`reg_ss`, :func:`ivreg_ss`, :func:`shock_level_iv`,
        :func:`multi_shock_iv` or :func:`share_iv`.
    se:
        Which standard errors of ``reg_ss`` / ``ivreg_ss`` results to show,
        among ``"homosk"``, ``"ehw"``, ``"region_cluster"`` and ``"akm"``
        (those not computed are skipped). Other results show their own.
    ci:
        Interval to show for ``reg_ss`` / ``ivreg_ss`` results (``"akm0"`` by
        default, any method name, or ``None``). An AKM0 set of two disjoint rays
        is shown as their union. For :func:`shock_level_iv` results any value
        shows the shock-level interval, except ``"null"``, which shows the
        null-imposed set.
    names:
        Column headers; defaults to (1), (2), ...
    rename:
        Display names of coefficients, e.g. ``{"shock": "Import exposure"}``.
    format:
        ``"markdown"``, ``"latex"`` (a ``booktabs`` table) or ``"frame"`` (a
        DataFrame of formatted strings).
    caption, label:
        LaTeX caption and label.
    """
    models = list(models)
    if not models:
        raise ValueError("give at least one model")
    if format not in ("markdown", "latex", "frame"):
        raise ValueError("format must be 'markdown', 'latex' or 'frame'")
    rename = rename or {}
    heads = list(names) if names is not None else [f"({j + 1})" for j in range(len(models))]
    if len(heads) != len(models):
        raise ValueError("names must have one entry per model")
    cells = [_cells(m, se, ci) for m in models]

    rows: list[tuple[str, str]] = []  # (kind, label)
    values: dict[tuple[str, str], list[str]] = {}

    def put(key, j, text):
        if key not in values:
            rows.append(key)
            values[key] = [""] * len(models)
        values[key][j] = text

    coef_order: list[str] = []
    for c in cells:
        for var, _, _ in c["coefs"]:
            if var not in coef_order:
                coef_order.append(var)
    se_order = ["homosk", "ehw", "region_cluster", "akm", "shock", "robust"]
    for var in coef_order:
        shown = rename.get(var, var)
        for j, c in enumerate(cells):
            for v, b, _ in c["coefs"]:
                if v == var:
                    put(("coef", shown), j, _num(b, digits))
        for m in se_order:
            for j, c in enumerate(cells):
                for v, _, ses in c["coefs"]:
                    if v == var:
                        for mm, s in ses:
                            if mm == m:
                                put(("se", f"{shown}|{m}"), j, f"({_num(s, digits)})")
    for j, c in enumerate(cells):
        for lab, lo, hi, *rest in c["ci"]:
            pieces = rest[0] if rest and rest[0] is not None and len(rest[0]) > 1 else [(lo, hi)]
            text = " \u222a ".join(
                f"[{_num(float(a), digits)}, {_num(float(b), digits)}]" for a, b in pieces
            )
            put(("ci", lab), j, text)
    for j, c in enumerate(cells):
        for lab, v in c["stats"]:
            if v is None:
                continue
            one_decimal = lab.startswith(("Effective", "First-stage"))
            put(("stat", lab), j, _num(v, 1 if one_decimal else digits))

    def row_label(key) -> str:
        kind, lab = key
        if kind == "se":
            return f"  SE: {_SE_LABELS[lab.split('|')[1]]}"
        return lab

    labels = [row_label(k) for k in rows]
    frame = pd.DataFrame([values[k] for k in rows], index=labels, columns=heads)
    if format == "frame":
        return frame
    if format == "markdown":
        lines = ["| | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
        for k, lab in zip(rows, labels, strict=True):
            lines.append(f"| {lab.strip()} | " + " | ".join(values[k]) + " |")
        return "\n".join(lines)
    return _latex(rows, labels, values, heads, caption, label)


def _tex(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for ch in "&%$#_":
        s = s.replace(ch, "\\" + ch)
    return s


def _latex(rows, labels, values, heads, caption, label) -> str:
    out = []
    if caption or label:
        out += ["\\begin{table}[htbp]", "\\centering"]
        if caption:
            out.append(f"\\caption{{{_tex(caption)}}}")
        if label:
            out.append(f"\\label{{{label}}}")
    out.append("\\begin{tabular}{l" + "c" * len(heads) + "}")
    out.append("\\toprule")
    out.append(" & " + " & ".join(_tex(h) for h in heads) + " \\\\")
    out.append("\\midrule")
    prev = None
    for k, lab in zip(rows, labels, strict=True):
        if prev is not None and k[0] in ("ci", "stat") and prev not in ("ci", "stat"):
            out.append("\\midrule")
        if prev == "ci" and k[0] == "stat":
            out.append("\\midrule")
        text = ("\\quad " if k[0] == "se" else "") + _tex(lab.strip())
        cells = [
            _tex(v).replace("-", "$-$").replace("\u221e", "$\\infty$").replace("\u222a", "$\\cup$")
            for v in values[k]
        ]
        out.append(text + " & " + " & ".join(cells) + " \\\\")
        prev = k[0]
    out += ["\\bottomrule", "\\end{tabular}"]
    if caption or label:
        out.append("\\end{table}")
    return "\n".join(out)
