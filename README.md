# LLM Abliteration & Quantization: Research-Grade Implementation

A comprehensive resource for Large Language Model optimization and modification. This repository implements and explains published quantization and refusal-direction methods, for interpretability and safety research and for efficient inference.

> **Status (January 2027):** the code was audited against current research and tooling. See the [audit report](./docs/research_audit_2027-01.md) for what works, what changed and what is still missing. Sections marked *planned* describe work that is not in the repository yet.

## 🚀 Repository Features

### Production-Ready CLI Tools
```bash
# Quantize a model (qlora, int8, gptq, awq or smoothquant)
python -m llm_toolkit quantize --model facebook/opt-125m --bits 4 --method qlora

# Ablate the refusal direction in the last layer
python -m llm_toolkit abliterate --model HuggingFaceTB/SmolLM2-135M-Instruct --strength 0.8 --method orthogonal

# Simulated quantization of a vision-language model
python -m llm_toolkit multimodal --model openai/clip-vit-base-patch32 --optimize both

# Distributed quantization (experimental, not tested on more than one GPU)
python -m llm_toolkit distributed --model facebook/opt-125m --gpus 2 --strategy tensor_parallel
```

### Advanced Research Implementations
- **GPTQ**: Post-training quantization (Frantar et al., 2022), through the GPTQModel library
- **AWQ**: Simplified demo of activation-aware weight quantization (Lin et al., 2023)
- **QLoRA**: The paper's model configuration, with NF4 and double quantization demos
- **BitNet b1.58**: Ternary weight demo on pretrained models (Ma et al., 2024)
- **Combined Optimization**: Abliteration applied to a quantized model
- **Multi-modal Support**: Simulated quantization for CLIP, BLIP-2 and LLaVA

### Educational Content
- **Paper Implementations**: QLoRA is implemented; [the others are planned](./educational_content/paper_implementations/README.md)
- **Beginner to Advanced**: Complete learning path with interactive examples
- **Research Extensions**: Novel techniques and combinations

---

## 📚 Repository Structure

### Core Implementations
- **[Advanced Quantization](./advanced_quantization/)** - GPTQ, AWQ, SmoothQuant implementations
- **[LLM Toolkit](./llm_toolkit/)** - Production CLI tools and APIs
- **[Research Extensions](./research_extensions/)** - Abliteration combined with quantization
- **[Educational Content](./educational_content/)** - Paper implementations and tutorials

### Traditional Guides (Enhanced)
- **[Abliteration Guide](./abliteration/README.md)** - Enhanced with new research
- **[Quantization Guide](./quantization/quantization_all_levels.md)** - Comprehensive reference

---

## 🔬 Research Topics (planned)

These are planned topics. There is no code for them in the repository yet, except for CLIP in `llm_toolkit/multimodal.py`.

### Google Research Integration
- **PaLM Quantization**: Pathways Language Model optimization
- **Flan-T5 Compression**: Instruction-tuned model quantization
- **Gemini Efficiency**: Multimodal model optimization techniques

### Meta Research Implementation
- **LLaMA Quantization**: Complete optimization suite
- **Code Llama**: Code generation model compression
- **Research-grade abliteration**: Based on latest interpretability research

### OpenAI Techniques
- **GPT Model Compression**: Generative model optimization
- **CLIP Efficiency**: Vision-language model quantization
- **Multimodal Optimization**: Cross-modal efficiency techniques

### Academic Research
- **MIT CSAIL**: Hardware-aware quantization
- **Stanford HAI**: Human-centered AI optimization
- **UC Berkeley**: Efficient transformer architectures
- **CMU**: Advanced compression techniques

---

## 🛠️ Quick Start

### 🚀 **5-Minute Quick Start**
```bash
# Clone and instantly start building
git clone https://github.com/Jayanth-reflex/llm-abliteration-quantization
cd llm-abliteration-quantization/practical_projects/level_1_beginner/smart_chatbot

# Launch your first optimized chatbot in 5 minutes
python quick_start.py --business-type coffee_shop --setup-time 5min

# Your chatbot will open at: http://localhost:8501
```

### 🎯 **Project-Based Learning**
```bash
# Build real applications while learning
cd practical_projects/

# Level 1: Smart Business Chatbot (4-6 hours)
cd level_1_beginner/smart_chatbot
python implementation/step_01_setup.py

# Level 2: Multi-Language Support (planned)  
cd level_2_intermediate/multilingual_system
python project_manager.py --start

# Level 3: Research Assistant (planned)
cd level_3_advanced/research_assistant
jupyter notebook project_tutorial.ipynb
```

### 📱 **Interactive Learning Tools**
```bash
# Visual learning map - explore your path
open docs/visual_learning_map.html

# Interactive model comparison dashboard
streamlit run examples/interactive/model_comparison_dashboard.py

# Hands-on Jupyter tutorials
jupyter notebook tutorials/beginner/01_quantization_basics.ipynb
```

### 💻 **Production CLI Tools**
```bash
# Quantize a model (qlora, int8, gptq, awq or smoothquant)
python -m llm_toolkit quantize --model facebook/opt-125m --bits 4 --method qlora

# Ablate the refusal direction in the last layer
python -m llm_toolkit abliterate --model HuggingFaceTB/SmolLM2-135M-Instruct --strength 0.8 --method orthogonal

# Simulated quantization of a vision-language model
python -m llm_toolkit multimodal --model openai/clip-vit-base-patch32 --optimize both

# Distributed quantization (experimental, not tested on more than one GPU)
python -m llm_toolkit distributed --model facebook/opt-125m --gpus 2 --strategy tensor_parallel
```

### 🐍 **Python API for Developers**
```python
# Ternary weight demo (BitNet b1.58)
from research_2024.bitnet_implementation import BitNetQuantizer

quantizer = BitNetQuantizer("facebook/opt-125m")
model = quantizer.quantize_model()

# GPTQ (needs: pip install gptqmodel)
from advanced_quantization.gptq_implementation import GPTQQuantizer

quantizer = GPTQQuantizer("HuggingFaceTB/SmolLM2-135M-Instruct", bits=4)
model = quantizer.quantize_model(save_dir="./smollm2-gptq")
```

---

## 📊 Benchmark Results

Earlier versions of this README listed benchmark figures that had no source and no script to reproduce them. They were removed; the [audit report](./docs/research_audit_2027-01.md) lists them.

### Measured in this repository
`facebook/opt-125m`, measured with `benchmarks/comprehensive_benchmark.py` on 2027-01-01 (CPU only, torch 2.16.0, transformers 5.27.1, bitsandbytes 0.51.0):

| Loading mode | Weights in memory | Perplexity (WikiText-2 sample, lower is better) | LAMBADA sample |
|--------------|-------------------|--------------------------------------------------|----------------|
| FP16 | 238.9 MB | 65.3 | 0.24 |
| bitsandbytes INT8 | 157.9 MB | 65.3 | 0.24 |
| bitsandbytes NF4 (4-bit) | 117.4 MB | 68.6 | 0.24 |

This is one run on one small model with small samples (100 lines and 50 examples), and the perplexity method differs from the papers. Use it only to compare these three rows. Small models shrink less than 4x because the embeddings are not quantized.


### Reported by the papers
| Method | What the paper reports |
|--------|------------------------|
| [QLoRA](https://arxiv.org/abs/2305.14314) | Finetuning a 65B model needs less than 48 GB of GPU memory instead of more than 780 GB |
| [BitNet b1.58](https://arxiv.org/abs/2402.17764) | 2.60x to 3.55x less memory and 1.23x to 2.71x lower latency than FP16 LLaMA-style models of the same size, for models trained from scratch |

Paper results depend on the model, hardware and evaluation. Run [`benchmarks/comprehensive_benchmark.py`](./benchmarks/comprehensive_benchmark.py) on your own setup before you rely on them.

---

## 🎓 Educational Features

### 📖 Interactive Learning System
- **[Beginner Tutorials](./tutorials/beginner/)**: Step-by-step Jupyter notebooks with live code
- **[Paper Implementations](./educational_content/paper_implementations/)**: QLoRA, with more planned
- **[Interactive Dashboard](./examples/interactive/)**: Real-time model comparison and analysis
- **[Comprehensive Benchmarks](./benchmarks/)**: Research-grade evaluation suites

### 🎯 Complete Learning Paths

#### 🌱 **Beginner Path** (2-4 hours)
```bash
# Start your journey
jupyter notebook tutorials/beginner/01_quantization_basics.ipynb
python -m llm_toolkit quantize --model gpt2 --method qlora --bits 4
streamlit run examples/interactive/model_comparison_dashboard.py
```

#### 🚀 **Intermediate Path** (4-8 hours)
```bash
# Advanced techniques
python -m llm_toolkit quantize --model facebook/opt-125m --method awq
python benchmarks/comprehensive_benchmark.py
```

#### 🔬 **Research Path** (8+ hours)
```bash
# Latest research implementations
python educational_content/paper_implementations/core/qlora_paper.py
python research_extensions/combined_optimization.py
```

### 📊 Interactive Features
- **Live Model Comparison**: Compare quantization methods in real-time
- **Performance Visualization**: Interactive charts and graphs
- **Quality Assessment**: Automated evaluation metrics
- **Export Capabilities**: Generate reports and presentations

---

## 🔬 Research Questions

### Combined Optimization
- **Quantization-Aware Abliteration**: How quantization affects refusal behaviors
- **Selective Topic Abliteration**: Target specific topics while preserving capabilities
- **Efficiency Analysis**: Optimal combinations for different use cases

### Multi-Modal Advances
- **Vision-Language Quantization**: Separate optimization for vision and language components
- **Cross-Modal Efficiency**: Maintaining alignment while reducing precision
- **Hardware-Aware Optimization**: GPU-specific optimizations

---

## 🤝 Contributing

We welcome contributions from researchers and practitioners:

### Research Contributions
- Novel quantization techniques
- Abliteration methodology improvements
- Multi-modal optimization advances
- Benchmark improvements

### Implementation Contributions
- New paper implementations
- Performance optimizations
- Educational content
- Bug fixes and improvements

---

## 📚 Citation

If you use this repository in your research, please cite:

```bibtex
@misc{llm-optimization-toolkit,
  title={LLM Optimization Toolkit: Research-Grade Quantization and Abliteration},
  author={Research Team},
  year={2024},
  url={https://github.com/Jayanth-reflex/llm-abliteration-quantization}
}
```

---

## ⚖️ License & Ethics

- **Research Use**: All implementations are for research and educational purposes
- **Ethical Guidelines**: Please consider implications of model modifications
- **Responsible AI**: Follow best practices for AI safety and alignment
- **Academic Integrity**: Proper attribution to original research papers

---

## 🔗 Resources & References

### Core Papers
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [GPTQ: Accurate Post-Training Quantization](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [SmoothQuant: Accurate and Efficient Post-Training Quantization](https://arxiv.org/abs/2211.10438)
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
- [The Era of 1-bit LLMs (BitNet b1.58)](https://arxiv.org/abs/2402.17764)
- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
- [Abliteration tutorial (Maxime Labonne)](https://huggingface.co/blog/mlabonne/abliteration)

More recent work is listed in the [abliteration guide](./abliteration/README.md#references) and the [quantization guide](./quantization/quantization_all_levels.md#recent-research-2024-2026).

### Libraries & Tools
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
- [PEFT](https://github.com/huggingface/peft)
- [GPTQModel](https://github.com/ModelCloud/GPTQModel) (replaces AutoGPTQ, archived in April 2025)
- [llm-compressor](https://github.com/vllm-project/llm-compressor) (includes AWQ; AutoAWQ was archived in May 2025)

---

## 🗺️ Interactive Visual Learning Map

**🎯 Navigate Your Personalized Learning Journey**

<div align="center">
  <a href="docs/visual_learning_map.html">
    <img src="https://img.shields.io/badge/🗺️_Interactive_Learning_Map-Click_to_Explore-blue?style=for-the-badge&logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjQiIGhlaWdodD0iMjQiIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTEyIDJMMTMuMDkgOC4yNkwyMCA5TDEzLjA5IDE1Ljc0TDEyIDIyTDEwLjkxIDE1Ljc0TDQgOUwxMC45MSA4LjI2TDEyIDJaIiBzdHJva2U9IndoaXRlIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPgo8L3N2Zz4K" alt="Interactive Learning Map"/>
  </a>
</div>

**🌟 Features:**
- **Visual Navigation**: Interactive node-based learning paths
- **Personalized Routes**: Choose beginner, intermediate, advanced, or research tracks
- **Progress Tracking**: Monitor your learning journey and time investment
- **2024-2025 Research**: Latest breakthroughs integrated into learning paths
- **Smart Filtering**: Filter by topic, difficulty, research source, and year

---

## 🚀 Get Started Now!

### 🎯 **Choose Your Learning Adventure:**

<table>
<tr>
<td width="25%">

**🌱 Complete Beginner**
```bash
# 5-minute chatbot
cd practical_projects/level_1_beginner/smart_chatbot
python quick_start.py

# Visual learning map
open docs/visual_learning_map.html

# Interactive tutorial
jupyter notebook project_tutorial.ipynb
```
*Build: Smart Business Chatbot*  
*Time: 4-6 hours*

</td>
<td width="25%">

**🚀 Intermediate Developer**
```bash
# Multi-language system (planned)
cd practical_projects/level_2_intermediate/multilingual_system
python project_manager.py --start

# Interactive dashboard
streamlit run examples/interactive/model_comparison_dashboard.py
```
*Build: Translation Platform*  
*Time: 8-12 hours*

</td>
<td width="25%">

**🔬 Advanced Researcher**
```bash
# Research assistant (planned)
cd practical_projects/level_3_advanced/research_assistant
jupyter notebook project_tutorial.ipynb

# Latest 2024 research
python research_2024/bitnet_implementation.py
```
*Build: AI Research Platform*  
*Time: 15-20 hours*

</td>
<td width="25%">

**⚡ Instant Demo**
```bash
# Quantize a small model
python -m llm_toolkit quantize \
  --model facebook/opt-125m \
  --method qlora
```
*Experience: Quantization CLI*  
*Time: 5 minutes*

</td>
</tr>
</table>

### 🛠️ **Real-World Projects You'll Build**

<div align="center">

| 🎯 **Project** | 🏢 **Industry** | 💡 **What You Learn** | 📊 **Target (not measured)** |
|----------------|------------------|------------------------|----------------|
| **Smart Chatbot** | Small Business | Quantization, Deployment | 80% cost reduction |
| **Translation Platform** (planned) | Global Commerce | Multi-modal, Scaling | 50+ languages |
| **Content Moderator** (planned) | Social Media | Abliteration, Ethics | 95% accuracy |
| **Research Assistant** (planned) | Academia | Advanced AI, Analysis | 1000+ papers/hour |
| **Edge AI System** (planned) | IoT/Mobile | Extreme optimization | <100ms response |

</div>

---

## 🔥 **Advanced Quantization Methods: Status**

| Method | Status here | Paper |
|--------|-------------|-------|
| BitNet b1.58 | Ternary weight demo, not trained from scratch: [`bitnet_implementation.py`](./research_2024/bitnet_implementation.py) | [arXiv:2402.17764](https://arxiv.org/abs/2402.17764) |
| QuIP# | Planned | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) |
| MoE quantization | Planned | |

---

## 🎓 **Comprehensive Learning Experience**

### 📚 **Multi-Modal Learning System**

<div align="center">

| 🎯 **Learning Style** | 🛠️ **Resources** | 📊 **Progress Tracking** |
|----------------------|-------------------|--------------------------|
| **Visual Learners** | Interactive maps, charts, diagrams | Real-time progress visualization |
| **Hands-On Learners** | Jupyter notebooks, live coding | Code completion tracking |
| **Research-Oriented** | Paper implementations, benchmarks | Research milestone tracking |
| **Quick Learners** | CLI tools, one-command solutions | Speed completion metrics |

</div>

### 🗺️ **Personalized Learning Paths**

```mermaid
graph TD
    A[🌱 Start Here] --> B{Choose Your Path}
    B --> C[🌱 Beginner: Quantization Basics]
    B --> D[🚀 Intermediate: Advanced Methods]
    B --> E[🔬 Advanced: Research Implementation]
    B --> F[🎓 Expert: Novel Research]
    
    C --> G[Interactive Tutorials]
    C --> H[Visual Comparisons]
    C --> I[Hands-On Practice]
    
    D --> J[Paper Implementations]
    D --> K[Benchmarking Suite]
    D --> L[Production Tools]
    
    E --> M[2024 Breakthroughs]
    E --> N[Combined Techniques]
    E --> O[Novel Research]
    
    F --> P[Quantum-Classical Hybrid]
    F --> Q[Neuromorphic Computing]
    F --> R[Research Collaboration]
```

### 🎯 **Smart Learning Features**

- **🧠 Adaptive Difficulty**: Content adjusts to your skill level
- **📊 Progress Analytics**: Track learning velocity and comprehension
- **🎯 Personalized Recommendations**: AI-suggested next topics
- **🏆 Achievement System**: Unlock badges and certifications
- **👥 Community Learning**: Collaborate with other learners
- **📱 Mobile-Friendly**: Learn anywhere, anytime

---

<div align="center">

### 🏆 **Complete LLM Optimization Resource**

</div>

<table>
<tr>
<td width="20%">

**🔬 Research Excellence**
- QLoRA paper implementation
- BitNet b1.58 demo
- Academic collaboration

</td>
<td width="20%">

**🛠️ Production Ready**
- Enterprise-grade CLI tools
- Scalable architectures
- Performance optimized
- Industry partnerships

</td>
<td width="20%">

**🎓 Educational Pioneer**
- Interactive learning maps
- Visual progress tracking
- Multi-modal content
- Personalized paths

</td>
<td width="20%">

**🚀 Innovation Leader**
- Novel research combinations
- Breakthrough implementations
- Future-ready techniques
- Open-source community

</td>
<td width="20%">


</td>
</tr>
</table>

---

## 🎉 **Join the Revolution**

<div align="center">

### **🚀 Ready to Transform Your LLM Optimization Journey?**

<a href="docs/visual_learning_map.html">
  <img src="https://img.shields.io/badge/🗺️_Start_Interactive_Journey-Click_Here-success?style=for-the-badge&logo=rocket" alt="Start Journey"/>
</a>

<a href="examples/interactive/model_comparison_dashboard.py">
  <img src="https://img.shields.io/badge/📊_Launch_Dashboard-Compare_Models-blue?style=for-the-badge&logo=chart-line" alt="Launch Dashboard"/>
</a>

<a href="research_2024/">
  <img src="https://img.shields.io/badge/🔬_Explore_2024_Research-Latest_Breakthroughs-purple?style=for-the-badge&logo=microscope" alt="2024 Research"/>
</a>

</div>



</div>

---
