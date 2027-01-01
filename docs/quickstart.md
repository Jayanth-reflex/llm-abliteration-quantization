# 🚀 Quick Start Guide

Welcome to the LLM Optimization Toolkit! This guide will get you up and running in minutes, whether you're a beginner or an advanced practitioner.

## 📋 Prerequisites

### System Requirements
- **Python**: 3.11+ (needed by current PEFT, Transformers and GPTQModel)
- **GPU**: NVIDIA GPU with 8GB+ VRAM (optional but recommended)
- **RAM**: 16GB+ system memory
- **Storage**: 10GB+ free space

### Hardware Recommendations
| Use Case | GPU | RAM | Storage |
|----------|-----|-----|---------|
| Learning/Small Models | GTX 1080 (8GB) | 16GB | 20GB |
| Research/Medium Models | RTX 3080 (12GB) | 32GB | 50GB |
| Production/Large Models | RTX 4090 (24GB) | 64GB | 100GB |

## 🔧 Installation

### Option 1: Quick Install (Recommended)
```bash
# Clone the repository
git clone https://github.com/Jayanth-reflex/llm-abliteration-quantization
cd llm-abliteration-quantization

# Install with conda (recommended)
conda create -n llm-opt python=3.11
conda activate llm-opt
pip install -r requirements.txt

# Verify installation
python -m llm_toolkit --version
```

### Option 2: Development Install
```bash
# For contributors and advanced users
git clone https://github.com/Jayanth-reflex/llm-abliteration-quantization
cd llm-abliteration-quantization

pip install -r requirements.txt pytest

# Run tests (small random models, no downloads, CPU is enough)
python -m pytest tests/
```

### Option 3: Docker Install (planned)

## 🎯 Your First 5 Minutes

### 1. Test Your Installation (30 seconds)
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

### 2. Quantize Your First Model (2 minutes)
```bash
# Start with a small model
python -m llm_toolkit quantize \
    --model facebook/opt-125m \
    --method qlora \
    --bits 4 \
    --output ./my_first_quantized_model
```

### 3. Test the Quantized Model (1 minute)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load your quantized model
model = AutoModelForCausalLM.from_pretrained("./my_first_quantized_model")
tokenizer = AutoTokenizer.from_pretrained("./my_first_quantized_model")

# Generate text
inputs = tokenizer("The future of AI is", return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 4. Compare Methods (1.5 minutes)
```bash
# Try different quantization methods
python -m llm_toolkit quantize --model facebook/opt-125m --method int8 --bits 8
python -m llm_toolkit quantize --model facebook/opt-125m --method awq --bits 4

# GPTQ needs "pip install gptqmodel" and a model stored as safetensors
python -m llm_toolkit quantize --model HuggingFaceTB/SmolLM2-135M-Instruct --method gptq --bits 4

# Compare models
python tools/model_analyzer.py --compare gpt2,distilgpt2 --metric performance
```

## 🎓 Learning Paths

### Path 1: Complete Beginner (2-4 hours)
```bash
# Start here if you're new to quantization
cd tutorials/beginner/

# Interactive tutorial
jupyter notebook 01_quantization_basics.ipynb
# 02_your_first_quantization.ipynb and 03_understanding_results.ipynb are planned
```

### Path 2: Intermediate Developer (4-8 hours)
```bash
# Notebooks are planned. Until then, read and run the scripts:
python advanced_quantization/awq_implementation.py
python educational_content/paper_implementations/core/qlora_paper.py
```

### Path 3: Research/Advanced (8+ hours)
```bash
# Notebooks are planned. Until then, read and run the scripts:
python research_2024/bitnet_implementation.py
python research_extensions/combined_optimization.py
python benchmarks/comprehensive_benchmark.py
```

## 🔥 Common Use Cases

### Use Case 1: Reduce Model Size for Deployment
```bash
# Quantize a 7B model to fit on consumer GPU
python -m llm_toolkit quantize \
    --model meta-llama/Llama-2-7b-hf \
    --method qlora \
    --bits 4 \
    --output ./llama2-7b-4bit

# Expected: 13GB → 3.5GB (4x compression)
```

### Use Case 2: Remove Model Refusals for Research
```bash
# Ablate the refusal direction for research purposes (use a chat model that refuses)
python -m llm_toolkit abliterate \
    --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --method selective \
    --strength 0.8 \
    --target-topics harmful illegal \
    --output ./smollm2-abliterated
```

### Use Case 3: Optimize Multimodal Models
```bash
# Simulate low precision in CLIP (the saved model is not smaller or faster)
python -m llm_toolkit multimodal \
    --model openai/clip-vit-base-patch32 \
    --optimize both \
    --vision-bits 8 \
    --language-bits 4 \
    --output ./clip-optimized
```

### Use Case 4: Distributed Quantization (experimental, not tested on more than one GPU)
```bash
# Distribute large model across multiple GPUs
python -m llm_toolkit distributed \
    --model meta-llama/Llama-2-13b-hf \
    --gpus 4 \
    --strategy tensor_parallel \
    --bits 4 \
    --output ./llama2-13b-distributed
```

## 🛠️ Essential Commands

### Model Information
```bash
# Architecture, memory and latency of a model
python tools/model_analyzer.py --model facebook/opt-125m

# Compare models
python tools/model_analyzer.py --compare gpt2,distilgpt2
```

### Advanced Options
```bash
# Custom calibration data
python -m llm_toolkit quantize \
    --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --method gptq \
    --calibration-data ./my_calibration.json \
    --group-size 64

# Selective abliteration with custom topics
python -m llm_toolkit abliterate \
    --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --method selective \
    --target-topics violence illegal harmful

# Your own prompt pairs ("refusal_prompt", "normal_prompt"); not used by "selective"
python -m llm_toolkit abliterate \
    --model HuggingFaceTB/SmolLM2-135M-Instruct \
    --method orthogonal \
    --refusal-data ./custom_refusals.json
```

## 🔍 Troubleshooting

### Common Issues

#### Issue 1: CUDA Out of Memory
```bash
# Solution: use 4-bit loading or a smaller model
python -m llm_toolkit quantize --model facebook/opt-125m --method qlora --bits 4
```

#### Issue 2: Import Errors
```bash
# Check dependencies
pip install --upgrade transformers torch bitsandbytes

# Verify CUDA installation
python -c "import torch; print(torch.cuda.is_available())"
```

#### Issue 3: Slow Performance
```bash
# Enable optimizations
export CUDA_LAUNCH_BLOCKING=0
export TOKENIZERS_PARALLELISM=true

```

### Getting Help
```bash
# Built-in help
python -m llm_toolkit --help
python -m llm_toolkit quantize --help

# Verbose output for debugging
python -m llm_toolkit --verbose quantize --model facebook/opt-125m

# Check system compatibility
python scripts/setup_environment.py --mode check-only
```

## 📊 Performance Expectations

Weight memory follows from the number of bits: 4 bytes per parameter in FP32, 2 in FP16, about 1 in INT8 and about 0.5 in 4-bit. Embeddings, norms and quantization constants add to this, so small models shrink less than 4x from FP16.

Speed and quality depend on the model, method and hardware. Quantized models can be slower than FP16, for example on CPU. Measure your own setup with `benchmarks/comprehensive_benchmark.py`.

## 🎯 Next Steps

### For Beginners
1. Complete the [Beginner Tutorial Series](../tutorials/beginner/)
2. Try the [Interactive Examples](../examples/interactive/)
3. Ask questions in [GitHub issues](https://github.com/Jayanth-reflex/llm-abliteration-quantization/issues)

### For Developers
1. Explore [Advanced Techniques](../advanced_quantization/)
2. Read [Paper Implementations](../educational_content/paper_implementations/)
3. Contribute to [Open Issues](https://github.com/Jayanth-reflex/llm-abliteration-quantization/issues)

### For Researchers
1. Review [Research Extensions](../research_extensions/)
2. Implement Novel Techniques (planned)
3. Submit [Research Contributions](../CONTRIBUTING.md#research-claims)

## 📚 Additional Resources

- **Documentation**: Full Documentation (planned)
- **API Reference**: [API Docs](./api/)
- **Examples**: [Code Examples](../examples/)
- **Tutorials**: [Tutorial Index](../tutorials/)
- **Community**: [Issues](https://github.com/Jayanth-reflex/llm-abliteration-quantization/issues)

---

**Ready to dive deeper? Choose your learning path above or explore our [comprehensive tutorials](../tutorials/)!**