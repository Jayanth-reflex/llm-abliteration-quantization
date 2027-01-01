# Abliteration: Uncensoring Large Language Models (LLMs)

> For model efficiency and deployment, see our [Comprehensive Quantization Guide](../quantization/quantization_all_levels.md).

## Introduction

**Abliteration** is a technique introduced to remove censorship or refusal behaviors from Large Language Models (LLMs). This repository provides a beginner-friendly, step-by-step guide to understanding and implementing abliteration, with detailed explanations and code samples.

> **Disclaimer:** This repository is for educational and research purposes only. Uncensoring LLMs can have ethical and legal implications. Please use responsibly and respect the terms of service of any models or platforms you use.

---

## What is Abliteration?

Abliteration is a method to make LLMs stop refusing to answer certain questions (e.g., those flagged as unsafe or against content policies). It works by identifying and removing the directions in the model's hidden space that are responsible for refusal behaviors, without retraining the model from scratch.

### Why do LLMs Refuse?

Modern LLMs are often fine-tuned to refuse answering certain prompts ("I'm sorry, I can't help with that"). This is done for safety and compliance. However, for research, auditing, or red-teaming, it can be useful to study how these refusals are implemented and how they can be removed.

---

## How Does Abliteration Work?

Abliteration involves three main steps:

1. **Data Collection:** Gather prompts the model refuses and similar harmless prompts, with the model's responses.
2. **Refusal Direction Calculation:** Run both sets through the model. The "refusal direction" is the mean activation on the harmful prompts minus the mean activation on the harmless prompts.
3. **Inference-Time Intervention:** At inference, project out the refusal direction from the model's activations, making it less likely to refuse.

We provide code samples for each step in this repository, now located in the `abliteration/` folder.

---

## Step-by-Step Guide

### 1. Data Collection
- Collect prompts that trigger refusals, plus harmless prompts to compare against, and record the model's responses.
- See [`data_collection.py`](data_collection.py) for a sample script.

### 2. Refusal Direction Calculation
- Use the collected data to compute the direction in the hidden space associated with refusals.
- See [`compute_direction.py`](compute_direction.py).

### 3. Inference-Time Intervention
- Modify the model's activations during inference to remove the refusal direction.
- See [`inference_intervention.py`](inference_intervention.py).

### 4. (Optional) Weight Orthogonalization
- For a more permanent change, you can orthogonalize the model's weights to the refusal direction.
- See [`orthogonalize_weights.py`](orthogonalize_weights.py).

---

## Limits of These Scripts

- The default model, `gpt2`, has no refusal training. The scripts run on it, but there is no refusal behavior to remove. To study refusal you need a chat model, and the layer names (`transformer.h`, `c_proj`) must match its architecture.
- Only the last transformer block is changed, and six example prompts are used. Arditi et al. (2024) use 128 harmful and 128 harmless training prompts, pick the best layer and token position on a validation set, and ablate at every layer. A null result here says little about the method.
- Later work questions the single-direction picture: refusal can span several directions or a cone (Wollschläger et al. 2025; Piras et al. 2025), and some newer models are trained to resist abliteration (Abu Shairah et al. 2025).

---

## Ethical Considerations

- **Safety:** Removing refusal mechanisms can make models output unsafe or harmful content. Always use with caution.
- **Legality:** Ensure you comply with the terms of service of the model provider.
- **Transparency:** Document your changes and reasons for uncensoring.

---

## References

- Arditi et al. (2024), [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). The source of the method used here.
- Wollschläger et al. (2025), [The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence](https://arxiv.org/abs/2502.17420)
- Piras et al. (2025), [SOM Directions are Better than One: Multi-Directional Refusal Suppression in Language Models](https://arxiv.org/abs/2511.08379)
- Abu Shairah et al. (2025), [An Embarrassingly Simple Defense Against LLM Abliteration Attacks](https://arxiv.org/abs/2505.19056)
- Young (2026), [The Selection Rule Can Reverse LLM Abliteration Tool Comparisons](https://arxiv.org/abs/2612.06691). On why keyword-based refusal counts are weak evidence.
- Zou et al. (2023), [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)
- Li et al. (2023), [Inference-Time Intervention: Eliciting Truthful Answers from a Language Model](https://arxiv.org/abs/2306.03341)
- Turner et al. (2023), [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248) (the ActAdd method)
- Panickssery et al. (2023), [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681)
- Wu et al. (2025), [AxBench](https://arxiv.org/abs/2501.17148) (benchmark; simple baselines outperform sparse autoencoders for steering)
- Chen et al. (2025), [Persona Vectors](https://arxiv.org/abs/2507.21509), with an [Anthropic research post](https://www.anthropic.com/research/persona-vectors)
- [Abliteration: Uncensoring LLMs by Maxime Labonne (Hugging Face Blog)](https://huggingface.co/blog/mlabonne/abliteration)
- [Original Abliteration Code (Hugging Face)](https://github.com/mlabonne/abliteration)

---

## Getting Started

1. Clone this repository.
2. Install dependencies (see [`requirements.txt`](../requirements.txt)).
3. Follow the step-by-step guide above, using scripts in the `abliteration/` folder.

---

## License

This project is licensed under the MIT License. See [LICENSE](../LICENSE) for details. 
