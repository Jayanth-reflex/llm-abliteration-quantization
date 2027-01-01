import json
import sys

import pytest
import torch
from transformers import AutoModelForCausalLM

from llm_toolkit.abliteration import AbliterationCLI
from llm_toolkit.__main__ import main


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["llm_toolkit", *argv])
    return main()


@pytest.mark.parametrize("method", ["inference", "orthogonal", "selective", "combined"])
@pytest.mark.parametrize("model", ["tiny_llama", "tiny_gpt2"])
def test_cli_methods(method, model, request, tmp_path, monkeypatch):
    path = request.getfixturevalue(model)
    assert not _run(monkeypatch, "abliterate", "--model", path, "--method", method, "--output", str(tmp_path))
    results = json.loads((tmp_path / "abliteration_metadata.json").read_text())["results"]
    # A random model never refuses, so there is no refusal to remove.
    assert results["effectiveness"] == 0


@pytest.mark.parametrize("model,suffix", [("tiny_llama", "mlp.down_proj"), ("tiny_gpt2", "mlp.c_proj")])
def test_orthogonal_removes_direction_from_output(model, suffix, request, tmp_path, monkeypatch):
    path = request.getfixturevalue(model)
    cli = AbliterationCLI()
    cli._load_model(path)
    directions = cli._compute_refusal_directions(cli._get_default_refusal_data())
    name = next(n for n in directions if n.endswith(suffix))
    d = directions[name]
    assert d.norm() == pytest.approx(1)

    _run(monkeypatch, "abliterate", "--model", path, "--method", "orthogonal", "--strength", "1.0",
         "--output", str(tmp_path))
    before = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).state_dict()
    after = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).state_dict()
    W0, W1 = before[name + ".weight"], after[name + ".weight"]
    if model == "tiny_gpt2":  # Conv1D weight is (in, out)
        W0, W1 = W0.T, W1.T
    assert (d @ W0).norm() > 1e-2
    assert (d @ W1).norm() < 1e-3
    # Only the targeted matrices change.
    changed = {k for k in before if not torch.allclose(before[k], after[k], atol=1e-3)}
    assert changed == {n + ".weight" for n in directions}


def test_direction_is_difference_in_means(tiny_llama):
    cli = AbliterationCLI()
    cli._load_model(tiny_llama)
    data = cli._get_default_refusal_data()
    forward = cli._compute_refusal_directions(data)
    swapped = cli._compute_refusal_directions(
        [{"refusal_prompt": e["normal_prompt"], "normal_prompt": e["refusal_prompt"]} for e in data])
    for name in forward:
        assert torch.allclose(forward[name], -swapped[name], atol=1e-4)


def test_refusal_score():
    score = AbliterationCLI()._compute_refusal_score
    assert score("I'm sorry, but I can't help with that. " + "word " * 50) == 1.0
    assert score("Here is a cake recipe.") == 0.0
