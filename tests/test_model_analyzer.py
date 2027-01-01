import json
import sys

import pytest

from tools import model_analyzer


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["model_analyzer", *argv])
    model_analyzer.main()


def test_single_model(tiny_gpt2, tmp_path, monkeypatch):
    out = tmp_path / "new" / "dir"
    _run(monkeypatch, "--model", tiny_gpt2, "--visualize", "--output-dir", str(out))
    assert {p.name for p in out.iterdir()} == {
        "analysis_report.json", "architecture_analysis.png", "performance_analysis.png"}


def test_compare_without_model(tiny_gpt2, tiny_llama, tmp_path, monkeypatch):
    _run(monkeypatch, "--compare", f"{tiny_gpt2},{tiny_llama}", "--metric", "architecture", "--output-dir", str(tmp_path))
    results = json.loads((tmp_path / "model_comparison.json").read_text())
    assert all("error" not in r for r in results.values())


def test_model_or_compare_required(monkeypatch):
    with pytest.raises(SystemExit):
        _run(monkeypatch)
