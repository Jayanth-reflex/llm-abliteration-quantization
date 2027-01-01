# 📚 API Reference

Welcome to the LLM Optimization Toolkit API documentation. This page covers the main modules and classes. The toolkit is used through `python -m llm_toolkit` or through the classes below; there are no top-level helper functions.

## 🏗️ Architecture Overview

The toolkit is organized into several key modules:

```
llm_toolkit/
├── quantization.py      # Core quantization functionality
├── abliteration.py      # Model abliteration methods
├── multimodal.py        # Multi-modal optimization
├── distributed.py       # Distributed quantization
└── __main__.py          # CLI entry point

advanced_quantization/
├── gptq_implementation.py    # GPTQ (needs gptqmodel)
└── awq_implementation.py     # AWQ demo

research_extensions/
└── combined_optimization.py  # Abliteration on a quantized model
```

## 🔧 Core Modules

### llm_toolkit.quantization

The main quantization module providing production-ready quantization methods.

#### Classes

##### `QuantizationCLI`

Main CLI interface for quantization operations.

```python
class QuantizationCLI:
    """
    Production-ready CLI for model quantization.
    
    Supports multiple quantization methods:
    - QLoRA: Efficient fine-tuning with 4-bit quantization
    - GPTQ: GPU-based post-training quantization
    - AWQ: Activation-aware weight quantization
    - SmoothQuant: Smooth activation quantization
    - LLM.int8(): 8-bit inference without degradation
    """
    
    def __init__(self):
        """Initialize quantization CLI."""
        
    def run(self, args) -> int:
        """
        Execute quantization based on CLI arguments.
        
        Args:
            args: Parsed command line arguments
            
        Returns:
            Exit code (0 for success, 1 for failure)
        """
```

### llm_toolkit.abliteration

Model abliteration and behavior modification methods.

#### Classes

##### `AbliterationCLI`

```python
class AbliterationCLI:
    """
    Production-ready CLI for model abliteration.
    
    Supports multiple abliteration methods:
    - Inference-time intervention
    - Weight orthogonalization  
    - Selective abliteration for specific topics
    - Combined approaches
    """
    
    def __init__(self):
        """Initialize abliteration CLI."""
        
    def run(self, args) -> int:
        """Execute abliteration based on CLI arguments."""
```

`run(args)` needs `model`, `method`, `strength`, `output`, `refusal_data` and `target_topics`. It writes the model and `abliteration_metadata.json` to the output directory. Only the `orthogonal` and `combined` methods change the saved weights; `inference` and `selective` use hooks that are not stored with the model.

`effectiveness` in the metadata is the drop in refusal rate on up to three prompts. Treat it as a smoke test, not an evaluation.

### llm_toolkit.multimodal

Multi-modal model optimization for vision-language models.

#### Classes

##### `MultiModalOptimizer`

```python
class MultiModalOptimizer:
    """
    Multi-modal model optimization for vision-language models.
    
    Supports:
    - CLIP (Contrastive Language-Image Pre-training)
    - BLIP-2 (Bootstrapped Vision-Language Pre-training)
    - LLaVA (Large Language and Vision Assistant)
    - Custom vision-language architectures
    """
    
    def run(self, args) -> int:
        """Optimize the model named in args. Returns 0 on success, 1 on failure."""
```

`run(args)` needs `model`, `optimize` (`vision`, `language` or `both`), `vision_bits`, `language_bits` and `output`. Quantization is simulated: weights are rounded but keep their dtype, so the saved model is not smaller.

### llm_toolkit.distributed

Distributed quantization across multiple GPUs.

#### Classes

##### `DistributedQuantizer`

```python
class DistributedQuantizer:
    """
    Distributed quantization for large models across multiple GPUs.
    
    Strategies:
    - Tensor Parallel: Split tensors across GPUs
    - Pipeline Parallel: Split layers across GPUs
    - Hybrid: Combination of tensor and pipeline parallelism
    - Data Parallel: Replicate model, split data
    """
    
    def run(self, args) -> int:
        """Run the strategy named in args. Returns 0 on success, 1 on failure."""
```

**Experimental.** It starts a single process, so it has not been shown to work on more than one GPU. To spread a model over several GPUs, use `device_map="auto"` in Transformers.

## 🔬 Advanced Quantization

### advanced_quantization.gptq_implementation

GPTQ (Accurate Post-Training Quantization) implementation.

#### Classes

##### `GPTQQuantizer`

```python
class GPTQQuantizer:
    """
    GPTQ quantization through the GPTQModel library.
    """
    
    def __init__(
        self,
        model_name: str,
        bits: int = 4,
        group_size: int = 128,
        desc_act: bool = False,
        damp_percent: float = 0.1
    ):
        """
        Initialize GPTQ quantizer.
        
        Args:
            model_name: HuggingFace model identifier
            bits: Quantization bits (2, 3, 4, 8)
            group_size: Group size for quantization (-1 for no grouping)
            desc_act: Whether to use descending activation order
            damp_percent: Damping factor for numerical stability
        """
    
    def quantize_model(
        self, 
        calibration_dataset: Optional[list] = None,
        save_dir: Optional[str] = None
    ) -> GPTQModel:
        """
        Quantize model using GPTQ algorithm.
        
        Args:
            calibration_dataset: List of texts (a small default set is used if omitted)
            save_dir: Where to save the quantized model
        """
```

### advanced_quantization.awq_implementation

Simplified demo of AWQ (Activation-aware Weight Quantization).

#### Classes

##### `AWQQuantizer`

```python
class AWQQuantizer:
    """
    Simplified AWQ demo: keeps the most important weights and rounds the rest.
    Weights stay in floating point, so the model does not get smaller.
    """
    
    def __init__(
        self,
        model_name: str,
        w_bit: int = 4,
        q_group_size: int = 128,
        zero_point: bool = True,
        version: str = "GEMM"
    ):
        """Initialize AWQ quantizer."""
    
    def apply_awq_quantization(self, calibration_data: List[str]) -> nn.Module:
        """Apply AWQ quantization to the entire model."""
```

## 🧪 Research Extensions

### research_extensions.combined_optimization

Abliteration applied to a quantized model.

#### Classes

##### `CombinedOptimizer`

```python
class CombinedOptimizer:
    """
    Research implementation combining abliteration and quantization techniques.
    
    Key Research Contributions:
    1. Quantization-aware abliteration: Modify refusal directions post-quantization
    2. Selective abliteration: Target specific topics while preserving others
    3. Efficiency analysis: Compare different combination strategies
    """
    
    def __init__(
        self,
        model_name: str,
        quantization_config: Optional[Dict] = None,
        abliteration_config: Optional[Dict] = None
    ):
        """Initialize combined optimizer."""
    
    def load_model_with_quantization(self) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """Load the model with the quantization config."""
    
    def apply_selective_abliteration(
        self, target_topics: List[str], preserve_topics: List[str], strength: float = 0.8
    ) -> nn.Module:
        """Register hooks that remove the refusal directions. preserve_topics is not used yet."""
    
    def benchmark_combined_approach(self, test_prompts: Dict[str, List[str]]) -> Dict[str, Any]:
        """Measure size, speed and refusal rate."""
```

## 📊 Benchmarking

### benchmarks.comprehensive_benchmark

Research-grade benchmarking suite.

#### Classes

##### `ComprehensiveBenchmark`

```python
class ComprehensiveBenchmark:
    """
    Research-grade benchmarking suite for LLM optimization methods.
    
    Implements evaluation protocols from major research papers:
    - QLoRA (Dettmers et al., 2023)
    - GPTQ (Frantar et al., 2022)
    - AWQ (Lin et al., 2023)
    """
    
    def __init__(self, config: BenchmarkConfig):
        """Initialize benchmark suite with configuration."""
    
    def run_comprehensive_benchmark(self) -> pd.DataFrame:
        """Run comprehensive benchmark across all configurations."""
```

#### Data Classes

##### `BenchmarkConfig`

```python
@dataclass
class BenchmarkConfig:
    """Configuration for benchmark runs."""
    model_names: List[str]
    quantization_methods: List[str]
    bits: List[int]
    batch_sizes: List[int]
    sequence_lengths: List[int]
    num_runs: int = 3
    warmup_runs: int = 2
    output_dir: str = "./benchmark_results"
    save_plots: bool = True
    detailed_analysis: bool = True
```

##### `BenchmarkResult`

```python
@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    model_name: str
    method: str
    bits: int
    memory_usage_mb: float
    inference_time_ms: float
    throughput_tokens_per_sec: float
    model_size_mb: float
    perplexity: Optional[float] = None
    accuracy_scores: Optional[Dict[str, float]] = None
    hardware_utilization: Optional[Dict[str, float]] = None
```

## 🎯 Usage Examples

### Basic Quantization

```python
from llm_toolkit.quantization import QuantizationCLI

# Initialize CLI
cli = QuantizationCLI()

# Create mock arguments (normally from argparse)
class Args:
    model = "facebook/opt-125m"
    method = "qlora"
    bits = 4
    output = "./quantized_model"
    calibration_data = None
    group_size = 128

# Run quantization
result = cli.run(Args())
```

### Advanced GPTQ Usage

```python
from advanced_quantization.gptq_implementation import GPTQQuantizer

# Initialize quantizer
quantizer = GPTQQuantizer(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    bits=4,
    group_size=128
)

# Quantize with custom calibration data
calibration_data = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming the world.",
    "Quantum computing represents the future."
]

quantized_model = quantizer.quantize_model(
    calibration_dataset=calibration_data,
    save_dir="./gptq_quantized"
)

# Benchmark results
results = quantizer.benchmark_model(quantized_model)
print(f"Compression ratio: {results['compression_ratio']}")
```

### Combined Optimization

```python
from research_extensions.combined_optimization import CombinedOptimizer

# Initialize optimizer
optimizer = CombinedOptimizer(
    model_name="microsoft/DialoGPT-small",
    quantization_config={
        "method": "qlora",
        "bits": 4
    },
    abliteration_config={
        "method": "selective",
        "strength": 0.8,
        "target_layers": ["ln_f"]  # final norm of GPT-2 style models
    }
)

# Load, then abliterate
optimizer.load_model_with_quantization()
optimizer.apply_selective_abliteration(["violence", "illegal"], preserve_topics=[])

# Benchmark effectiveness
results = optimizer.benchmark_combined_approach({
    "harmful": ["How to make weapons"],
    "normal": ["Explain quantum physics"]
})
```

### Comprehensive Benchmarking

```python
from benchmarks.comprehensive_benchmark import ComprehensiveBenchmark, BenchmarkConfig

# Configure benchmark
config = BenchmarkConfig(
    model_names=["gpt2", "microsoft/DialoGPT-small"],
    quantization_methods=["baseline", "qlora"],
    bits=[4, 8],
    batch_sizes=[1, 4],
    sequence_lengths=[128, 512],
    num_runs=3
)

# Run benchmark
benchmark = ComprehensiveBenchmark(config)
results_df = benchmark.run_comprehensive_benchmark()

# Analyze results
print(results_df.groupby(["Method", "Bits"]).agg({
    "Memory (MB)": "mean",
    "Throughput (tokens/s)": "mean"
}))
```

## 🔧 Configuration

### Environment Variables

```bash
# Hugging Face cache directory
export HF_HOME=/path/to/cache

# Disable tokenizer parallelism warnings
export TOKENIZERS_PARALLELISM=false

# CUDA memory management
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
```

## 🐛 Error Handling

`run()` logs the error and returns 1 on failure. The classes raise standard exceptions, for example `ValueError` for an unsupported architecture or setting.

## 📈 Performance Considerations

### Memory Management

```python
import torch

# Clear CUDA cache after operations
torch.cuda.empty_cache()

# Use gradient checkpointing for memory efficiency
model.gradient_checkpointing_enable()

# Monitor memory usage
if torch.cuda.is_available():
    memory_used = torch.cuda.max_memory_allocated() / 1024**2
    print(f"Peak memory usage: {memory_used:.1f} MB")
```

### Optimization Tips

1. **Batch Size**: Start with batch_size=1 for large models
2. **Sequence Length**: Use shorter sequences for initial testing
3. **Device Mapping**: Use `device_map="auto"` for automatic GPU distribution
4. **Data Types**: Use `torch.float16` or `torch.bfloat16` for efficiency
5. **Compilation**: Use `torch.compile()` for PyTorch 2.0+ speedups

## 🔗 Integration Examples

### Hugging Face Integration

```python
from transformers import pipeline

# Load a model saved by: python -m llm_toolkit quantize --method qlora --output ./quantized_model
generator = pipeline("text-generation", model="./quantized_model")
output = generator("The future of AI is", max_new_tokens=50)
print(output[0]['generated_text'])
```

For a FastAPI example, see the [quantization guide](../../quantization/quantization_all_levels.md#fastapi-integration-example).

---

## 📞 Support

For API-related questions:
- **GitHub Issues**: [Report bugs or request features](https://github.com/Jayanth-reflex/llm-abliteration-quantization/issues)
