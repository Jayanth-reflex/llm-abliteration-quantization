"""Every relative link in the Markdown files must point to a file that exists."""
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
