import pytest
from datasets import Dataset

from benchmarks import comprehensive_benchmark as cb


@pytest.fixture
def bench(tmp_path, monkeypatch):
    text = Dataset.from_dict({"text": ["some text to score with the model", "another line of text"]})
    monkeypatch.setattr(cb, "load_dataset", lambda *a, **k: text)
    monkeypatch.setattr(cb.evaluate, "load", lambda *a, **k: None)

    def make(model, methods):
        return cb.ComprehensiveBenchmark(cb.BenchmarkConfig(
            model_names=[model], quantization_methods=methods, bits=[4, 8], batch_sizes=[1],
            sequence_lengths=[8], num_runs=1, warmup_runs=1, output_dir=str(tmp_path)))
    return make


def test_benchmark_runs_and_labels_rows(bench, tiny_llama):
    df = bench(tiny_llama, ["baseline", "qlora"]).run_comprehensive_benchmark()
    assert list(zip(df["Method"], df["Bits"])) == [("baseline", 16), ("qlora", 4), ("qlora", 8)]
    assert any("lambada" in c.lower() for c in df.columns)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_methods_without_backend_raise(bench, tiny_llama, method):
    with pytest.raises(NotImplementedError):
        bench(tiny_llama, [method])._load_model_with_config(tiny_llama, method, 4)
