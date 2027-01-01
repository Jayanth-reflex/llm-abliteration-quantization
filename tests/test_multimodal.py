from types import SimpleNamespace

import pytest
import torch
from transformers import (AutoModelForImageTextToText, Blip2Config, Blip2ForConditionalGeneration, CLIPConfig,
                          CLIPModel, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration)
from transformers import CLIPVisionConfig

from llm_toolkit import multimodal

SMALL = dict(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
VISION = dict(SMALL, image_size=16, patch_size=8)
TEXT = dict(SMALL, vocab_size=64)


def _clip():
    return CLIPModel(CLIPConfig(text_config=dict(TEXT, projection_dim=8), vision_config=dict(VISION, projection_dim=8),
                                projection_dim=8))


def _blip2():
    return Blip2ForConditionalGeneration(Blip2Config(
        vision_config=VISION, qformer_config=dict(SMALL, encoder_hidden_size=16),
        text_config=dict(TEXT, model_type="opt", ffn_dim=16, word_embed_proj_dim=16)))


def _llava():
    return LlavaForConditionalGeneration(LlavaConfig(
        vision_config=CLIPVisionConfig(**VISION), text_config=LlamaConfig(**TEXT), image_token_index=5))


@pytest.mark.parametrize("name,build,load", [
    ("clip", _clip, CLIPModel),
    ("blip2", _blip2, Blip2ForConditionalGeneration),
    ("llava", _llava, AutoModelForImageTextToText),
])
@pytest.mark.parametrize("bits", [8, 4])
def test_saved_weights_are_quantized(name, build, load, bits, tmp_path, monkeypatch):
    processor = SimpleNamespace(save_pretrained=lambda path: None)
    for cls in ("CLIPProcessor", "AutoProcessor"):
        monkeypatch.setattr(multimodal, cls, SimpleNamespace(from_pretrained=lambda *a, **k: processor))
    source, out = tmp_path / f"tiny-{name}", tmp_path / "out"
    build().save_pretrained(source)
    args = SimpleNamespace(model=str(source), output=str(out), optimize="both", vision_bits=bits, language_bits=bits)
    assert multimodal.MultiModalOptimizer().run(args) == 0

    model = load.from_pretrained(out)
    for part in ("vision", "language_model" if name != "clip" else "text_model"):
        weights = [m.weight for n, m in model.named_modules() if part in n and isinstance(m, torch.nn.Linear)
                   and "projection" not in n and "projector" not in n]
        assert weights
        assert all(len(w.unique()) <= 2 ** bits for w in weights)
