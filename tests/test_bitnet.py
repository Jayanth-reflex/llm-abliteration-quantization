import pytest
import torch

from research_2024.bitnet_implementation import BitNetLinear, BitNetQuantizer, TernaryQuantization


def test_soft_quantization_keeps_sign_and_approaches_hard():
    x = torch.tensor([-3.0, -0.1, 0.1, 3.0])
    quantizer = TernaryQuantization(temperature=0.01)
    assert torch.allclose(quantizer(x, training=True), quantizer(x, training=False), atol=1e-2)
    assert quantizer(x, training=False).tolist() == [-1, 0, 0, 1]
    # Lower temperature is closer to the hard values.
    soft = TernaryQuantization(temperature=1.0)(x, training=True)
    assert 0 < soft[3] < 1


def test_quantized_model_uses_ternary_weights(tiny_llama, tmp_path):
    quantizer = BitNetQuantizer(tiny_llama, device="cpu")
    model = quantizer.quantize_model()
    layers = [m for m in model.modules() if isinstance(m, BitNetLinear)]
    assert len(layers) == 14  # 7 per Llama layer, 2 layers
    assert not any(m.training for m in layers)
    layer = layers[0]
    effective = layer(torch.eye(layer.in_features)).T
    assert len(effective.unique()) <= 3
    results = quantizer.benchmark_quantization()
    assert results["compression_ratio"] > 1
    quantizer.save_quantized_model(str(tmp_path))


def test_model_without_linear_layers_raises(tiny_gpt2):
    with pytest.raises(ValueError, match="Conv1D"):
        BitNetQuantizer(tiny_gpt2, device="cpu").quantize_model()
