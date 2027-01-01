# Research Audit, January 2027

This report covers the audit of the repository against research and tooling available on 2027-01-01: what the repository contains, what was wrong, what changed, and what was left alone and why.

## 1. Repository summary

**Purpose:** study refusal directions (abliteration) and quantization of LLMs, with teaching material around both.

| Part | Contents |
|------|----------|
| `abliteration/` | Four short scripts for GPT-2 style models: collect prompts, compute the direction, hook, edit weights |
| `llm_toolkit/` | CLI with `quantize`, `abliterate`, `multimodal`, `distributed` |
| `advanced_quantization/` | GPTQ wrapper and an AWQ demo |
| `research_2024/` | BitNet b1.58 demo |
| `research_extensions/` | Abliteration on a quantized model |
| `educational_content/` | QLoRA paper demo |
| `benchmarks/`, `tools/`, `examples/` | Benchmark suite, model analyzer, Streamlit dashboard |
| `practical_projects/`, `tutorials/` | One chatbot project and one notebook |
| `docs/` and root Markdown files | Guides, API reference, roadmap, FAQ |

**State before the audit:** no tests, no CI, no open issues on GitHub. `python -m llm_toolkit` did not start, `pip install -r requirements.txt` failed, and every `abliterate` method crashed. Much of the documentation described files and results that were not in the repository.

## 2. Scope

- Abliteration is fixed at the level of the published method (Arditi et al. 2024) and keeps the layer scope it had (see item C). Newer and stronger variants are cited but not implemented, because the brief was to add no new capabilities.
- The papers below were checked for title, authors and abstract on arXiv. Arditi, AWQ, BitNet b1.58, QuIP# and QLoRA were also checked in the full text for the specific points used here.

## 3. Sources

### Refusal directions
| Ref | Source | Used for |
|-----|--------|----------|
| R1 | [Arditi et al. 2024, Refusal Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) | Difference in means (2.3), refusal score (2.5), weight orthogonalization (4.1) |
| R2 | [Wollschläger et al. 2025, Geometry of Refusal](https://arxiv.org/abs/2502.17420) | More than one direction |
| R3 | [Piras et al. 2025, SOM Directions](https://arxiv.org/abs/2511.08379) (AAAI 2026) | More than one direction |
| R4 | [Abu Shairah et al. 2025, Defense Against Abliteration](https://arxiv.org/abs/2505.19056) | Models trained to resist it |
| R5 | [Young 2026, The Selection Rule Can Reverse Tool Comparisons](https://arxiv.org/abs/2612.06691) (single-author preprint) | Limits of keyword refusal counts |
| R6 | [Labonne, Abliteration tutorial](https://huggingface.co/blog/mlabonne/abliteration) | Practical version of R1 |

### Activation steering
| Ref | Source |
|-----|--------|
| S1 | [Zou et al. 2023, Representation Engineering](https://arxiv.org/abs/2310.01405) |
| S2 | [Li et al. 2023, Inference-Time Intervention](https://arxiv.org/abs/2306.03341) |
| S3 | [Turner et al. 2023, Activation Engineering](https://arxiv.org/abs/2308.10248) |
| S4 | [Panickssery et al. 2023, Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) |
| S5 | [Wu et al. 2025, AxBench](https://arxiv.org/abs/2501.17148) |
| S6 | [Chen et al. 2025, Persona Vectors](https://arxiv.org/abs/2507.21509) and [Anthropic's post](https://www.anthropic.com/research/persona-vectors) |

AxBench finds difference in means among the best methods for concept detection, while prompting beats all steering methods it tested. This supports the method used here for finding a direction. It does not show that steering is the best way to control a model.

### Quantization
| Ref | Source |
|-----|--------|
| Q1 | [Dettmers et al. 2023, QLoRA](https://arxiv.org/abs/2305.14314) |
| Q2 | [Frantar et al. 2022, GPTQ](https://arxiv.org/abs/2210.17323) |
| Q3 | [Lin et al. 2023, AWQ](https://arxiv.org/abs/2306.00978) |
| Q4 | [Xiao et al. 2022, SmoothQuant](https://arxiv.org/abs/2211.10438) |
| Q5 | [Dettmers et al. 2022, LLM.int8()](https://arxiv.org/abs/2208.07339) |
| Q6 | [Ma et al. 2024, BitNet b1.58](https://arxiv.org/abs/2402.17764), [2B4T report](https://arxiv.org/abs/2504.12285) |
| Q7 | [Tseng et al. 2024, QuIP#](https://arxiv.org/abs/2402.04396) |
| Q8 | [QuaRot](https://arxiv.org/abs/2404.00456), [SpinQuant](https://arxiv.org/abs/2405.16406), [SignRound](https://arxiv.org/abs/2309.05516), [SliderQuant](https://arxiv.org/abs/2603.25284) |
| Q9 | [Google, Gemma 3 QAT models](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/) |

### Quantization and refusal
| Ref | Source | Finding |
|-----|--------|---------|
| I1 | [Kharinaev et al. 2025](https://arxiv.org/abs/2502.15799) | PTQ and QAT can both degrade safety alignment |
| I2 | [Kadadekar 2026](https://arxiv.org/abs/2606.10154) (single-author preprint) | Quality metrics miss drops in refusal of 12 to 68 points |
| I3 | [Kaya 2026](https://arxiv.org/abs/2611.22186) (single-author preprint) | 4-bit shifts go in both directions |

These results do not agree on a single direction of effect, so the repository now says the question is open.

### Tooling
| Ref | Source |
|-----|--------|
| T1 | [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ), archived in April 2025 |
| T2 | [AutoAWQ](https://github.com/casper-hansen/AutoAWQ), archived in May 2025 |
| T3 | [GPTQModel](https://github.com/ModelCloud/GPTQModel) |
| T4 | [Transformers GPTQ documentation](https://huggingface.co/docs/transformers/quantization/gptq) |
| T5 | Behavior observed when running the code ("ran") |

## 4. Issues

Severity: **critical** means the feature does not run or gives a false result, **high** means wrong method or misleading claim, **medium** means partly broken, **low** means cosmetic.

### Fixed
| # | Severity | Issue | Source | Commit topic |
|---|----------|-------|--------|--------------|
| 1 | Critical | `llm_toolkit` failed on import (relative import above the package) | ran | llm_toolkit importable |
| 2 | Critical | `requirements.txt` could not be installed: `awq` is not on PyPI, `auto-gptq` does not build | ran, T1 | build |
| 3 | Critical | GPTQ used AutoGPTQ, which is archived and not supported by Transformers | T1, T3, T4 | llm_toolkit importable |
| 4 | Critical | All four `abliterate` methods and `combined_optimization.py` crashed with `KeyError` | ran | abliterate, combined |
| 5 | Critical | Two of the four `abliteration/` scripts crashed on shape errors | ran | abliteration |
| 6 | Critical | The benchmark reported FP16 models as 4-bit GPTQ and AWQ, and dynamic INT8 as 8-bit GPTQ and AWQ | code, Q2, Q3 | benchmarks |
| 7 | Critical | Multimodal 8-bit results were thrown away and 4-bit language quantization did nothing, but both were reported as applied | code | multimodal |
| 8 | High | The refusal direction was the first principal component of refusal prompts only, not a contrast with harmless prompts | R1 2.3 | abliteration |
| 9 | High | Weight orthogonalization used the input side of the matrix, so the direction stayed in the output | R1 4.1 | abliterate |
| 10 | High | `effectiveness` was 1 minus the refusal score, so a model that never refuses scored 100%. The score also shrank with response length and counted the prompt | R1 2.5 | abliterate, combined |
| 11 | High | BitNet soft quantization flipped signs and applied the temperature backwards. Layers stayed in training mode. The demo model had no layers that could be quantized | ran, Q6 | bitnet |
| 12 | High | The NF4 demo rounded absolute, unscaled weights upwards, so its error figure was meaningless | Q1 | qlora |
| 13 | High | The QLoRA file quoted sentences that are not in the paper, and compared with reference values that have no source | Q1 | qlora |
| 14 | High | Wrong or unfindable citations (section 6) | arXiv | docs |
| 15 | High | Benchmark tables and performance claims without a source (section 6) | Q6, Q7 | docs |
| 16 | Medium | AWQ scored output instead of input activations, and crashed on FP16 models | Q3, ran | AWQ |
| 17 | Medium | SmoothQuant crashed on FP16, and was presented as SmoothQuant although it is plain dynamic INT8 | Q4, ran | llm_toolkit importable |
| 18 | Medium | BLIP-2 checkpoints were loaded with the BLIP-1 class, and LLaVA without its LM head | ran | multimodal |
| 19 | Medium | LAMBADA evaluation crashed and its score was dropped; old dataset ids no longer load | ran | benchmarks |
| 20 | Medium | 4-bit parameter counts were half of the real number | PEFT, ran | qlora |
| 21 | Medium | The GPTQ size figure left out the packed weights: 54 MB reported for a 107 MB model | ran | gptq size |
| 22 | Medium | `model_analyzer.py --compare` needed `--model`, and failed if the output folder did not exist | ran | model_analyzer |
| 23 | Medium | The dashboard treated all prompts as one line | ran | dashboard |
| 24 | Medium | Deprecated `torch_dtype`, and `load_in_4bit=` passed directly to `from_pretrained` (now a `TypeError`) | ran | deprecated kwargs |
| 25 | Medium | The docs described commands, functions, exceptions, notebooks and files that do not exist, with about 50 broken links | code | docs |
| 26 | Medium | No tests | | all |
| 27 | Low | Static quantization was described as happening during training | Standard definition (calibration after training) | docs |

### Found, not fixed
| # | Severity | Issue | Why it was left |
|---|----------|-------|-----------------|
| A | High | `distributed` starts one process with `world_size=N`, so it would wait forever for the other ranks when N > 1. Its tensor parallelism is simulated and one 8-bit result is thrown away | Needs a redesign and several GPUs to test. Marked as experimental |
| B | High | The abliteration code passes raw prompts, without the model's chat template. R1 uses the template and measures at the tokens after the instruction. In our run SmolLM2-135M-Instruct refused none of the 3 test prompts even before the change, so there was no refusal to remove or measure | This would make the tool more effective rather than repair it. Owner's decision |
| C | Medium | The CLI and the `abliteration/` scripts change only the last layer (`combined_optimization.py` uses its `target_layers` setting, which matches every block on OPT models), with 5 to 6 prompt pairs and no validation. R1 uses 128 + 32 prompts per class and all layers | Same as B. Documented in `abliteration/README.md` |
| D | Medium | `trust_remote_code=True` is set by default in several loaders. It runs code from the model repository | Turning it off could break models that the owner uses |
| E | Medium | The AWQ demo is not real AWQ: it has no scale search, and weights stay in floating point | Use llm-compressor for real AWQ. Replacing the demo is the owner's decision |
| F | Medium | Claims about the community in `FAQ.md`, `community/README.md`, `ROADMAP.md` and `docs/learning_outcomes.md`: job placement rates, 500+ contributors, partnerships, Discord, email addresses, savings figures | They could not be checked. Removed after the audit at the owner's request, see `CHANGELOG.md` |
| G | Low | `preserve_topics`, `batch_sizes`, `sequence_lengths` and several `BitNetConfig` fields are accepted but never used | Unrelated dead code, listed only |
| H | Low | Perplexity is averaged over short, truncated paragraphs, and LAMBADA counts a word as correct only if it is one token. The numbers are not comparable with published ones | Documented here |
| I | Low | The chatbot's `project_tutorial.ipynb` is empty. (`.DS_Store` and the `your-repo` URLs were fixed after the audit) | Left untouched |
| J | Low | `docs/visual_learning_map.html` lists many files that do not exist | Only the E8P entry was changed |
| K | Low | GPT-2's output biases are not orthogonalized, although R1 includes them | Documented here |
| L | Low | `compression_ratio` and `memory_reduction` printed by `quantize` are computed from the bit width against FP32, not measured. Use the model size instead | Documented here |
| M | Medium | The chatbot demo from `quick_start.py` never loads a model. It writes a config for DialoGPT-small but answers with fixed replies to keywords | Found after the audit. The docs now say so |
| N | Low | The link to `github.com/mlabonne/abliteration` could not be confirmed from this environment | Left in place |

## 5. Behavior changes to review

- `effectiveness` has a new meaning: refusal rate before minus after. Old and new numbers are not comparable.
- `abliterate` no longer targets `lm_head`. It does not write to the residual stream, and it can share weights with the embedding.
- The benchmark raises an error for `gptq` and `awq`, and runs the baseline once per model, labeled 16-bit.
- `bitnet_implementation.py` raises an error when nothing can be quantized, and its demo uses `facebook/opt-125m`.
- QLoRA's LoRA adapters cover all linear layers, as in the paper.
- `multimodal` now really rounds the weights that it saves. The files do not get smaller.
- Python 3.11+ is needed, because of the current PEFT release.
- `scikit-learn` is no longer a requirement, since nothing imports it.

## 6. Claims and citations that were changed

Everything removed is still in the git history.

| Was | Now |
|-----|-----|
| "E8P: Efficient 8-bit Post-Training Quantization", arXiv:2401.12345 | Removed. That id is an unrelated paper (Distributionally Robust Receive Combining), and no E8P paper was found |
| MoE-Infinity, arXiv:2401.54321 | arXiv:[2401.14361](https://arxiv.org/abs/2401.14361), with the current title |
| BitNet b1.58 cited as arXiv:2310.11453 | arXiv:[2402.17764](https://arxiv.org/abs/2402.17764). The old id is the earlier 1-bit paper |
| "Quantum-Enhanced Neural Network Compression" (Sarah Chen et al.) and "Neuromorphic Quantization for Edge AI" (David Kim et al.) | Removed. Neither was found |
| BitNet: 10.4x memory, 95.8% performance, 8.2x speed | Paper, Table 1: 2.60x to 3.55x memory, 1.23x to 2.71x latency, trained from scratch |
| QuIP#: 8.1x, 97.2%, 6.4x. E8P: 4.0x, 98.1%, 3.8x | Removed, no source |
| QLoRA: 4x, 95% (also 95.2%, 3.2x). GPTQ: 4x, 97% (also 96.8%, 3.0x). AWQ: 4x, 98% | Removed, no source |
| Model size table by method (7B to 175B) in `research_2024/README.md` | Removed, no source |
| "QLoRA results reproduced within 2%", "GPTQ matched across 5 model sizes", "AWQ validated on 10+ architectures", "15% additional efficiency" | Removed, no script or data in the repository |
| "Up to 4x faster", "3x more requests", "95-98% retention", "97% code accuracy", "94% cross-modal alignment" | Removed, no source |
| Speed, quality and hardware timing tables in `docs/quickstart.md` and the table in `FAQ.md` | Replaced by what follows from the bit width |
| "15+" and "25+" paper implementations, "Completed" statuses | Replaced by the real status |
| `SmartChatbot` Python example in `README.md` (the class does not exist) | Replaced by examples that run |
| Examples for `DynamicQuantizer`, `GradientFreeQuantizer`, `QuIPSharpQuantizer`, `MoEQuantizer` and related CLI flags | Removed, the code does not exist |
| Docker, batch, `info`, `compare` and `benchmark` commands in `docs/quickstart.md` | Removed or replaced by `tools/model_analyzer.py` |
| `quantize_model()`, `abliterate_model()`, custom exceptions and JSON config files in `docs/api/index.md` | Replaced by the classes that exist |
| Contact addresses and community section in `research_2024/README.md` | Removed later, see item F |

The 2.0.0 entry in `CHANGELOG.md` is kept as written, with a note about its errors.

## 7. Verification

Environment: Linux, 4 CPU cores, no GPU, Python 3.13, torch 2.16.0, transformers 5.27.1, bitsandbytes 0.51.0, peft 0.22.0, gptqmodel 7.15.0 (separate environment).

```bash
python -m pytest tests/
```

The tests build tiny random models, so they need no downloads. They show that the code runs and does the arithmetic it claims. They do not show that a real model behaves differently.

Runs with real models:

| Run | Result |
|-----|--------|
| `llm_toolkit quantize` with `qlora`, `int8` (opt-125m) | Pass: 117.4 MB, 157.9 MB (FP16: 238.9 MB) |
| `llm_toolkit quantize --method gptq` (SmolLM2-135M-Instruct) | Pass: 256.6 MB to 107.4 MB |
| `llm_toolkit abliterate`, all four methods (SmolLM2-135M-Instruct) | Runs. Effectiveness 0.000 for all four, because the model refused no test prompt before the change. **No effect on refusal was shown** |
| `llm_toolkit multimodal` (CLIP ViT-B/32) | Pass. Size unchanged, as expected for simulated quantization |
| Four `abliteration/` scripts in order (gpt2) | Run to the end. GPT-2 is not trained to refuse, so this shows that the code works and nothing about refusal |
| `combined_optimization.py` (DialoGPT-small) | Runs to the end. Refusal rate 0 |
| `bitnet_implementation.py` (opt-125m) | Runs. The output text is degenerate (strings of commas), as expected when ternary weights are applied without retraining |
| `qlora_paper.py` (opt-350m) | Pass: 307.0 MB with LoRA, against 1263.4 MB in FP32. NF4 error 1.19x lower than uniform 4-bit |
| `comprehensive_benchmark.py` (opt-125m) | Pass. Numbers are in the README |
| `model_analyzer.py` (gpt2), dashboard (rendering only) | Pass |

**Not tested:** CUDA, more than one GPU, the minimum versions in `requirements.txt` (only the current versions), the chatbot project, real BLIP-2 and LLaVA checkpoints (tiny random ones only), and GPTQ loading outside GPTQModel.
