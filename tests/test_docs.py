"""Relative links in the Markdown files must work, and the notebooks must contain valid Python."""
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
FILES = [p for p in REPO.rglob("*.md") if not any(part.startswith(".") for part in p.relative_to(REPO).parts)]


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(REPO)))
def test_relative_links(path):
    links = re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8"))
    relative = [link.split("#")[0] for link in links if not link.startswith(("http", "#", "mailto:"))]
    assert [link for link in relative if not (path.parent / link).exists()] == []


@pytest.mark.parametrize("path", sorted((REPO / "examples").glob("*.ipynb")), ids=lambda p: p.name)
def test_notebook_code_is_valid_python(path):
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            lines = "".join(cell["source"]).split("\n")
            # "!" and "%" lines are for the notebook, not Python
            compile("\n".join("pass" if line.startswith(("!", "%")) else line for line in lines), cell["id"], "exec")
