import os
import re
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_readme_examples_run(capsys):
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) == 3
    ns: dict = {}
    exec(compile(blocks[0], "README.md", "exec"), ns)
    out = capsys.readouterr().out
    assert "AKM0" in out and "Shock-level IV" in out
    exec(compile(blocks[1], "README.md", "exec"), ns)  # continues the quick start
    out = capsys.readouterr().out
    for s in ("effective_n_shocks", "pre_trend", "y_lag", "LIML", "Appendix B.1"):
        assert s in out
    exec(compile(blocks[2], "README.md", "exec"), ns)  # panel with fixed effects
    out = capsys.readouterr().out
    assert "Two-way FE" in out and "SE: AKM" in out


@pytest.mark.skipif(not os.environ.get("SSIV_ADH_DIR"), reason="set SSIV_ADH_DIR to run")
def test_adh_example_runs(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["adh_replication.py", os.environ["SSIV_ADH_DIR"]])
    runpy.run_path(str(ROOT / "examples" / "adh_replication.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "-0.7742267" in out and "Rotemberg" in out
    assert "effective_n_clusters" in out and "incomplete-shares control" in out
