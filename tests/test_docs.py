"""Every Python block in the documentation runs (each page in its own namespace)."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = sorted([DOCS / "index.md", *DOCS.glob("recipes/*.md")])


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs(page, capsys):
    blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
    assert blocks, f"no Python blocks in {page.name}"
    ns: dict = {}
    for code in blocks:
        exec(compile(code, str(page), "exec"), ns)
    assert capsys.readouterr().out  # every page prints something
