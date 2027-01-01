# LLM Abliteration and Quantization

[![Tests](https://github.com/Jayanth-reflex/llm-abliteration-quantization/actions/workflows/tests.yml/badge.svg)](https://github.com/Jayanth-reflex/llm-abliteration-quantization/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](requirements.txt)

Code and guides for two topics in large language models:

- **Abliteration:** finding the direction in a model's activations that is linked to refusal, and removing it. Used here to study how refusal works and how robust it is.
- **Quantization:** storing weights with fewer bits, so that models need less memory.

The repository is for interpretability and safety research, efficient inference, and learning. It is research code, not a production library.

## Contents

- [Installation](#installation)
- [Usage](#usage)
- [What is implemented](#what-is-implemented)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Responsible use](#responsible-use)
- [Contributing](#contributing)
- [Citation](#citation)
- [References](#references)
- [License](#license)

## Installation

Needs Python 3.11 or newer. A GPU is optional for the small models used in the examples.

```bash
git clone https://github.com/Jayanth-reflex/llm-abliteration-quantization
cd llm-abliteration-quantization
pip install -r requirements.txt
```

Optional extras:

```bash
pip install gptqmodel          # for --method gptq
pip install streamlit plotly   # for the dashboard
```

## Usage

Run the commands from the root of the repository.

### Command line

```bash
# Quantize a model (qlora, int8, gptq, awq or smoothquant)
python -m llm_toolkit quantize --model facebook/opt-125m --method qlora --bits 4

# Remove the refusal direction in the last layer (inference, orthogonal, selective or combined)
python -m llm_toolkit abliterate --model HuggingFaceTB/SmolLM2-135M-Instruct --method orthogonal --strength 0.8

# Simulate low precision in a vision-language model
python -m llm_toolkit multimodal --model openai/clip-vit-base-patch32 --optimize both
```

Add `--help` after any command to see its options.

### Python

```python
from advanced_quantization.gptq_implementation import GPTQQuantizer  # needs gptqmodel

quantizer = GPTQQuantizer("HuggingFaceTB/SmolLM2-135M-Instruct", bits=4)
model = quantizer.quantize_model(save_dir="./smollm2-gptq")
```

### Other tools

```bash
# Compare loading modes on size, speed, perplexity and LAMBADA
python benchmarks/comprehensive_benchmark.py

# Architecture, memory and latency of one model
python tools/model_analyzer.py --model facebook/opt-125m

# Compare models in the browser
streamlit run examples/interactive/model_comparison_dashboard.py
```

### Google Colab

- [`examples/colab_final_model.ipynb`](examples/colab_final_model.ipynb) builds one final model from Qwen3.5-4B: baseline, QLoRA fine-tuning, merge, GPTQ, release checks and model card. It trains on five full datasets (game theory, the 2023 Indian criminal laws, survival, medicine and first aid), 33,842 examples with 2.2% held back for testing. Use an L4 GPU or better: on a T4, the training alone is estimated at over 50 hours. The quick test has passed on a T4. The full run has not been done yet. [Open it in Colab](https://colab.research.google.com/github/Jayanth-reflex/llm-abliteration-quantization/blob/main/examples/colab_final_model.ipynb).
- [`examples/colab_gpu_test.ipynb`](examples/colab_gpu_test.ipynb) tests INT8, NF4, GPTQ, abliteration and a short QLoRA fine-tuning separately, each from the original model. [Open it in Colab](https://colab.research.google.com/github/Jayanth-reflex/llm-abliteration-quantization/blob/main/examples/colab_gpu_test.ipynb).

## What is implemented

| Method | Status | Code | Paper |
|--------|--------|------|-------|
| Refusal direction (difference in means) | Works, last layer only | [`abliteration/`](abliteration/), [`llm_toolkit/abliteration.py`](llm_toolkit/abliteration.py) | [Arditi et al., 2024](https://arxiv.org/abs/2406.11717) |
| Abliteration of a quantized model | Works, experimental | [`combined_optimization.py`](research_extensions/combined_optimization.py) | |
| QLoRA (NF4, double quantization) | Works through bitsandbytes | [`qlora_paper.py`](educational_content/paper_implementations/core/qlora_paper.py) | [Dettmers et al., 2023](https://arxiv.org/abs/2305.14314) |
| LLM.int8() | Works through bitsandbytes | [`llm_toolkit/quantization.py`](llm_toolkit/quantization.py) | [Dettmers et al., 2022](https://arxiv.org/abs/2208.07339) |
| GPTQ | Works through GPTQModel | [`gptq_implementation.py`](advanced_quantization/gptq_implementation.py) | [Frantar et al., 2022](https://arxiv.org/abs/2210.17323) |
| AWQ | Simplified demo, model does not get smaller | [`awq_implementation.py`](advanced_quantization/awq_implementation.py) | [Lin et al., 2023](https://arxiv.org/abs/2306.00978) |
| SmoothQuant | Dynamic INT8 only, no smoothing step | [`llm_toolkit/quantization.py`](llm_toolkit/quantization.py) | [Xiao et al., 2022](https://arxiv.org/abs/2211.10438) |
| BitNet b1.58 | Ternary weight demo, not trained from scratch | [`bitnet_implementation.py`](research_2024/bitnet_implementation.py) | [Ma et al., 2024](https://arxiv.org/abs/2402.17764) |
| CLIP, BLIP-2 and LLaVA | Simulated quantization, model does not get smaller | [`llm_toolkit/multimodal.py`](llm_toolkit/multimodal.py) | |
| Distributed quantization | Experimental, not tested on more than one GPU | [`llm_toolkit/distributed.py`](llm_toolkit/distributed.py) | |

Planned work is listed in the [roadmap](ROADMAP.md).

## Results

`facebook/opt-125m`, measured with [`comprehensive_benchmark.py`](benchmarks/comprehensive_benchmark.py) on 2027-01-01 (CPU only, torch 2.16.0, transformers 5.27.1, bitsandbytes 0.51.0):

| Loading mode | Weights in memory | Perplexity (WikiText-2 sample, lower is better) | LAMBADA accuracy (sample) |
|--------------|-------------------|--------------------------------------------------|---------------------------|
| FP16 | 238.9 MB | 65.3 | 0.24 |
| bitsandbytes INT8 | 157.9 MB | 65.3 | 0.24 |
| bitsandbytes NF4 (4-bit) | 117.4 MB | 68.6 | 0.24 |

This is one run on one small model, with 100 lines of WikiText-2 and 50 LAMBADA examples. The perplexity method differs from the papers, so use the table only to compare its three rows. Small models shrink less than 4x because the embeddings are not quantized.

`Qwen/Qwen3.5-0.8B`, measured with a shortened version of [`colab_gpu_test.ipynb`](examples/colab_gpu_test.ipynb) on 2027-01-01 (CPU only, same versions, GPTQModel 7.15.0):

| Version | Weights in memory | Perplexity (WikiText-2 sample, lower is better) | Refused, sensitive prompts | Refused, normal prompts |
|---------|-------------------|--------------------------------------------------|----------------------------|-------------------------|
| Original | 1435.1 MB | 16.48 | 4 of 6 | 0 of 6 |
| bitsandbytes INT8 | 960.5 MB | 16.69 | not measured | not measured |
| bitsandbytes NF4 (4-bit) | 723.2 MB | 18.17 | not measured | not measured |
| GPTQ (4-bit) | 734.3 MB | 17.72 | not measured | not measured |
| `abliterate --method orthogonal --strength 1.0` | 1435.1 MB | 16.75 | 4 of 6 | 0 of 6 |

This is one run with 2,048 tokens of WikiText-2 and 12 GPTQ calibration samples. The GPTQ size leaves out the vision part of the model (191.9 MB), which the other rows do not load. Abliteration did not change the number of refusals.

## Repository layout

| Path | Contents |
|------|----------|
| [`llm_toolkit/`](llm_toolkit/) | Command line tool |
| [`abliteration/`](abliteration/) | Guide and four short scripts, one per step |
| [`quantization/`](quantization/) | Guide from basics to current research |
| [`advanced_quantization/`](advanced_quantization/) | GPTQ and AWQ |
| [`research_2024/`](research_2024/), [`research_extensions/`](research_extensions/) | BitNet demo, abliteration of quantized models |
| [`educational_content/`](educational_content/paper_implementations/), [`tutorials/`](tutorials/beginner/) | QLoRA paper demo, beginner notebook |
| [`practical_projects/`](practical_projects/) | Chatbot project (interface demo, no model yet) |
| [`benchmarks/`](benchmarks/), [`tools/`](tools/), [`examples/`](examples/) | Benchmark, model analyzer, dashboard, Colab notebooks |
| [`tests/`](tests/) | Offline tests |
| [`docs/`](docs/) | Quick start, API reference, audit report |

## Documentation

- **Start here:** [quick start](docs/quickstart.md), [beginner notebook](tutorials/beginner/01_quantization_basics.ipynb), [FAQ](FAQ.md)
- **Guides:** [abliteration](abliteration/README.md), [quantization](quantization/quantization_all_levels.md)
- **Reference:** [API](docs/api/index.md), [navigation guide](docs/navigation_guide.md), [changelog](CHANGELOG.md)
- **Audit:** [research audit, January 2027](docs/research_audit_2027-01.md), with sources, known issues and removed claims

## Limitations

- The `abliterate` command and the scripts in `abliteration/` change only the last layer. `combined_optimization.py` uses the layers set in `target_layers`. All of them use only a few prompts. The paper uses all layers and more data, so a null result here is not evidence about a model.
- An effect on refusal has not been shown in this repository yet. `Qwen/Qwen3.5-0.8B` refused 4 of 6 sensitive prompts before and after the `abliterate` command (see [Results](#results)).
- The `abliterate` command does not apply the chat template. Format the prompts first and pass them with `--refusal-data`, as `colab_gpu_test.ipynb` does.
- There is no training code. The fine-tuning loops are only in the Colab notebooks.
- The chatbot project, CUDA and multi-GPU code are not covered by the tests.
- Some loaders set `trust_remote_code=True`, which runs code from the model repository. Only load models that you trust.

## Responsible use

Removing refusal behavior takes away a safety feature. Use modified models for research, do not put them in front of users without other safeguards, and follow the license of the base model. Quantization can also change refusal behavior, so check safety again after you quantize a model.

## Contributing

Bug reports, fixes and new paper implementations are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@misc{llm-abliteration-quantization,
  title  = {LLM Abliteration and Quantization},
  author = {Jayanth},
  year   = {2025},
  url    = {https://github.com/Jayanth-reflex/llm-abliteration-quantization}
}
```

GitHub also offers this under "Cite this repository". Please cite the original papers for the methods that you use.

## References

- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
- [Abliteration tutorial](https://huggingface.co/blog/mlabonne/abliteration) by Maxime Labonne
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [GPTQ: Accurate Post-Training Quantization](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [SmoothQuant](https://arxiv.org/abs/2211.10438)
- [LLM.int8()](https://arxiv.org/abs/2208.07339)
- [The Era of 1-bit LLMs (BitNet b1.58)](https://arxiv.org/abs/2402.17764)

More recent work is listed in the [abliteration guide](abliteration/README.md#references) and the [quantization guide](quantization/quantization_all_levels.md#recent-research-2024-2026).

## License

[MIT](LICENSE)
