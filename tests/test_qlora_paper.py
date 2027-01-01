import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "educational_content/paper_implementations/core"))

from qlora_paper import QLoRAPaperImplementation


def test_nf4_beats_uniform_on_normal_weights():
    results = QLoRAPaperImplementation().demonstrate_nf4_quantization()
    assert results["nf4_quantization_error"] < 0.1 * results["original_weight_std"] ** 2
    assert results["nf4_improvement"] > 1


def test_double_quantization_matches_paper():
    results = QLoRAPaperImplementation().demonstrate_double_quantization()
    assert results["savings_bits_per_param"] == pytest.approx(0.373, abs=1e-3)


def test_full_demo(tiny_llama, tmp_path):
    impl = QLoRAPaperImplementation(tiny_llama)
    impl.load_model_paper_style()
    results = impl.run_paper_experiments()
    impl.compare_with_paper_results(results)
    impl.save_paper_reproduction(str(tmp_path))
    # 2 layers: 4 attention (32x32) and 3 MLP (32x64) matrices each; embeddings,
    # lm_head and 5 norms.
    expected = 2 * (4 * 64 * 64 + 3 * 64 * 128) + 2 * 128 * 64 + 5 * 64
    assert results["memory_analysis"]["base_model_params"] == expected
