import json

import pytest
import torch

from advanced_quantization.awq_implementation import AWQQuantizer
from llm_toolkit.__main__ import create_parser, main
from llm_toolkit.quantization import GPTQ_AVAILABLE


def test_cli_parser_builds():
    args = create_parser().parse_args(["quantize", "--model", "m"])
    assert (args.method, args.bits) == ("qlora", 4)


@pytest.mark.parametrize("method", ["qlora", "int8", "awq", "smoothquant"])
def test_quantize_cli(method, tiny_llama, tmp_path):
    assert main(["quantize", "--model", tiny_llama, "--method", method, "--output", str(tmp_path)]) == 0
    results = json.loads((tmp_path / "quantization_metadata.json").read_text())["results"]
    assert results["model_size_mb"] > 0


@pytest.mark.skipif(GPTQ_AVAILABLE, reason="gptqmodel installed")
def test_gptq_reports_missing_backend(tiny_llama, tmp_path, caplog):
    assert main(["quantize", "--model", tiny_llama, "--method", "gptq", "--output", str(tmp_path)]) == 1
    assert "pip install gptqmodel" in caplog.text


def test_awq_ranks_channels_by_input_magnitude():
    """On a square layer, importance must follow input channels, not output channels."""
    quantizer = AWQQuantizer("unused")
    quantizer.model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    quantizer.model.device = "cpu"

    class Batch(dict):
        def to(self, device):
            return self

    x = torch.tensor([[1.0, 100.0, 1.0, 1.0]])
    quantizer.tokenizer = lambda *a, **k: Batch(input=x)
    scales = quantizer.collect_activation_scales(["text"])
    assert torch.equal(scales["0"], x[0])

    importance = quantizer.compute_weight_importance(torch.ones(4, 4), scales["0"])
    assert (importance.argmax(dim=1) == 1).all()


def test_awq_preserves_requested_fraction_in_half_precision():
    weight = torch.randn(40, 50).half()
    out, mask, _ = AWQQuantizer("unused").quantize_weights_awq(weight, torch.ones(50))
    assert mask.float().mean().item() == pytest.approx(0.1, abs=0.02)
    assert torch.equal(out[mask], weight[mask])
