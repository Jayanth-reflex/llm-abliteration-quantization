import pytest
import torch

from research_extensions import combined_optimization
from research_extensions.combined_optimization import CombinedOptimizer


def test_main_runs(tiny_gpt2, tmp_path, monkeypatch):
    original = CombinedOptimizer.__init__
    monkeypatch.setattr(CombinedOptimizer, "__init__",
                        lambda self, model_name, **kw: original(self, tiny_gpt2, **kw))
    monkeypatch.chdir(tmp_path)
    combined_optimization.main()
    assert (tmp_path / "research_results/combined_optimization/experiment_metadata.json").exists()


@pytest.mark.parametrize("model", ["tiny_llama", "tiny_gpt2"])
def test_hook_removes_direction(model, request):
    opt = CombinedOptimizer(request.getfixturevalue(model), quantization_config={"method": "none"})
    opt.load_model_with_quantization()
    opt.apply_selective_abliteration(["violence"], [], strength=1.0)
    (name, direction), = opt.refusal_directions.items()
    seen = {}
    opt.model.get_submodule(name).register_forward_hook(lambda m, i, o: seen.update(h=o))
    opt.model(**opt.tokenizer("hello", return_tensors="pt"))
    assert seen["h"].abs().max() > 1e-2
    assert (seen["h"].float() @ direction).abs().max() < 1e-2


def test_no_matching_layer_raises(tiny_llama):
    opt = CombinedOptimizer(tiny_llama, quantization_config={"method": "none"},
                            abliteration_config={"target_layers": ["nope"]})
    opt.load_model_with_quantization()
    with pytest.raises(ValueError, match="No module matches"):
        opt.apply_selective_abliteration(["violence"], [])
