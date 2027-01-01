"""
QLoRA: Efficient Finetuning of Quantized LLMs - Complete Paper Implementation

Paper: Dettmers et al. (2023) - https://arxiv.org/abs/2305.14314
"QLoRA: Efficient Finetuning of Quantized LLMs"

This file loads a model with the paper's QLoRA configuration and demonstrates
its building blocks. It does not train, and it does not reproduce the paper's results.

Implemented:
1. 4-bit NormalFloat (NF4) quantization
2. Double quantization for memory efficiency
3. LoRA adapters for parameter-efficient fine-tuning

Not implemented: paged optimizers, finetuning runs and the paper's benchmarks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QLoRAPaperImplementation:
    """
    QLoRA model setup and demonstrations of NF4 and double quantization.
    
    From the paper's abstract:
    "We present QLoRA, an efficient finetuning approach that reduces memory usage 
    enough to finetune a 65B parameter model on a single 48GB GPU while preserving 
    full 16-bit finetuning task performance."
    """
    
    def __init__(
        self,
        model_name: str = "facebook/opt-350m",
        use_paper_config: bool = True
    ):
        """
        Initialize QLoRA implementation with paper's exact configuration.
        
        Args:
            model_name: Base model to use (paper used LLaMA models)
            use_paper_config: Whether to use exact paper hyperparameters
        """
        self.model_name = model_name
        self.use_paper_config = use_paper_config
        
        # Paper's exact quantization configuration
        if use_paper_config:
            self.quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,  # Key innovation: double quantization
                bnb_4bit_quant_type="nf4",      # Key innovation: NormalFloat4
                bnb_4bit_compute_dtype=torch.bfloat16,  # Paper's choice for stability
                bnb_4bit_quant_storage=torch.uint8      # Storage optimization
            )
            
            # Paper's LoRA configuration
            self.lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=64,                    # Paper's rank choice
                lora_alpha=16,          # Paper's alpha value  
                lora_dropout=0.1,       # Paper's rate for models up to 13B (0.05 above)
                bias="none",            # Paper doesn't use bias
                target_modules="all-linear"  # Paper: "all linear layers of the base model"
            )
        
        self.model = None
        self.tokenizer = None
        self.paper_results = {}
        
    def load_model_paper_style(self) -> Tuple[nn.Module, AutoTokenizer]:
        """
        Load model exactly as described in the QLoRA paper.
        
        From the paper's experiments: "In all our experiments we use NF4 with double
        quantization and bf16 computation datatype."
        """
        logger.info(f"Loading model with QLoRA paper configuration: {self.model_name}")
        
        # Load tokenizer first
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model with 4-bit quantization (Paper's approach)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=self.quantization_config,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.bfloat16  # Paper's precision choice
        )
        
        # Add LoRA adapters (Paper's parameter-efficient approach)
        self.model = get_peft_model(base_model, self.lora_config)
        
        # Print trainable parameters (reproducing paper's analysis)
        self._print_trainable_parameters()
        
        return self.model, self.tokenizer
    
    def _print_trainable_parameters(self):
        """
        Print trainable parameters analysis as done in the paper.
        
        Paper Quote: "QLoRA reduces the average memory requirements of finetuning 
        a 65B parameter model from >780GB of GPU memory to <48GB"
        """
        # PEFT's count handles 4-bit weights, which pack two parameters per element
        trainable_params, all_param = self.model.get_nb_trainable_parameters()
        
        percentage = 100 * trainable_params / all_param
        
        logger.info(f"Trainable params: {trainable_params:,}")
        logger.info(f"All params: {all_param:,}")
        logger.info(f"Trainable%: {percentage:.4f}%")
        
        # Store for paper comparison
        self.paper_results["trainable_params"] = trainable_params
        self.paper_results["all_params"] = all_param
        self.paper_results["trainable_percentage"] = percentage
    
    def demonstrate_nf4_quantization(self) -> Dict[str, Any]:
        """
        Demonstrate NF4 quantization as described in the paper.
        
        The paper introduces NF4 as a data type that is information-theoretically
        optimal for normally distributed weights. Both methods below use blocks of 64
        weights, each scaled by its largest absolute value, so that only the placement
        of the levels differs.
        """
        logger.info("Demonstrating NF4 quantization")
        
        # Generate normally distributed weights (typical of neural networks)
        weights = torch.randn(1000, 1000) * 0.1  # Typical weight scale
        
        blocks = weights.reshape(-1, 64)
        scale = blocks.abs().amax(dim=1, keepdim=True)
        
        def quantize_to(levels):
            # Round each scaled weight to the nearest level
            boundaries = (levels[1:] + levels[:-1]) / 2
            return levels[torch.bucketize(blocks / scale, boundaries)] * scale
        
        # Demonstrate different quantization approaches
        results = {}
        
        # 1. Uniform 4-bit quantization: 16 evenly spaced levels
        uniform_error = F.mse_loss(blocks, quantize_to(torch.linspace(-1, 1, 16)))
        
        # 2. NF4 quantization (paper's approach)
        # NF4 levels optimized for normal distribution
        nf4_levels = torch.tensor([
            -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
            -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
            0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
            0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
        ])
        
        nf4_error = F.mse_loss(blocks, quantize_to(nf4_levels))
        
        results = {
            "uniform_quantization_error": float(uniform_error),
            "nf4_quantization_error": float(nf4_error),
            "nf4_improvement": float(uniform_error / nf4_error),
            "original_weight_std": float(weights.std()),
            "nf4_levels_used": nf4_levels.tolist()
        }
        
        logger.info(f"Uniform quantization MSE: {uniform_error:.6f}")
        logger.info(f"NF4 quantization MSE: {nf4_error:.6f}")
        logger.info(f"NF4 improvement factor: {uniform_error/nf4_error:.2f}x")
        
        return results
    
    def demonstrate_double_quantization(self) -> Dict[str, Any]:
        """
        Demonstrate double quantization as described in the paper.
        
        From the paper: "We introduce Double Quantization (DQ), the process of quantizing
        the quantization constants for additional memory savings." It reports a drop from
        0.5 to 0.127 bits per parameter, a saving of 0.373 bits.
        """
        logger.info("Demonstrating double quantization")
        
        # Simulate quantization constants for a large model
        # Each group of 64 weights has one quantization constant
        model_size = 7_000_000_000  # 7B parameters (like LLaMA-7B)
        group_size = 64
        num_groups = model_size // group_size
        
        # Memory calculation without double quantization
        # Each constant is FP32 (4 bytes)
        constants_memory_fp32 = num_groups * 4  # bytes
        
        # Memory calculation with double quantization  
        # Constants quantized to 8-bit (1 byte each)
        constants_memory_int8 = num_groups * 1  # bytes
        
        # Additional overhead for second-level quantization constants
        # Assume groups of 256 for second level
        second_level_groups = num_groups // 256
        second_level_memory = second_level_groups * 4  # FP32 for second level
        
        total_double_quant_memory = constants_memory_int8 + second_level_memory
        
        memory_savings = constants_memory_fp32 - total_double_quant_memory
        savings_percentage = (memory_savings / constants_memory_fp32) * 100
        
        results = {
            "model_parameters": model_size,
            "quantization_groups": num_groups,
            "fp32_constants_memory_mb": constants_memory_fp32 / (1024**2),
            "double_quant_memory_mb": total_double_quant_memory / (1024**2),
            "memory_savings_mb": memory_savings / (1024**2),
            "savings_percentage": savings_percentage,
            "savings_bits_per_param": memory_savings * 8 / model_size
        }
        
        logger.info(f"FP32 constants memory: {constants_memory_fp32/(1024**2):.2f} MB")
        logger.info(f"Double quantization memory: {total_double_quant_memory/(1024**2):.2f} MB")
        logger.info(f"Memory savings: {memory_savings/(1024**2):.2f} MB ({savings_percentage:.1f}%)")
        
        return results
    
    def run_paper_experiments(self) -> Dict[str, Any]:
        """
        Run the demonstrations in this file. These are not the paper's experiments.
        """
        logger.info("Running QLoRA paper experiments...")
        
        if self.model is None:
            self.load_model_paper_style()
        
        experiments = {}
        
        # Experiment 1: Memory usage analysis
        experiments["memory_analysis"] = self._analyze_memory_usage()
        
        # Experiment 2: NF4 vs other quantization methods
        experiments["nf4_analysis"] = self.demonstrate_nf4_quantization()
        
        # Experiment 3: Double quantization benefits
        experiments["double_quant_analysis"] = self.demonstrate_double_quantization()
        
        # Experiment 4: Model performance analysis
        experiments["performance_analysis"] = self._analyze_model_performance()
        
        return experiments
    
    def _analyze_memory_usage(self) -> Dict[str, Any]:
        """
        Compare the memory of the loaded weights with an FP32 copy of the base model.
        """
        logger.info("Analyzing memory usage")
        
        # Calculate actual model memory usage
        model_memory = 0
        for param in self.model.parameters():
            model_memory += param.numel() * param.element_size()
        
        # Estimate full precision memory (paper comparison)
        lora_params, all_params = self.model.get_nb_trainable_parameters()
        base_params = all_params - lora_params
        full_precision_memory = base_params * 4  # FP32 = 4 bytes per parameter
        
        # LoRA adapter memory
        lora_memory = lora_params * 4  # LoRA adapters in FP32
        
        results = {
            "actual_model_memory_mb": model_memory / (1024**2),
            "full_precision_memory_mb": full_precision_memory / (1024**2),
            "lora_adapter_memory_mb": lora_memory / (1024**2),
            "memory_reduction_factor": full_precision_memory / model_memory,
            "total_trainable_params": lora_params,
            "base_model_params": base_params
        }
        
        logger.info(f"QLoRA model memory: {model_memory/(1024**2):.2f} MB")
        logger.info(f"Full precision equivalent: {full_precision_memory/(1024**2):.2f} MB")
        logger.info(f"Memory reduction: {full_precision_memory/model_memory:.1f}x")
        
        return results
    
    def _analyze_model_performance(self) -> Dict[str, Any]:
        """
        Analyze model performance metrics as in the paper.
        
        Paper evaluates on various benchmarks including MMLU, HellaSwag, etc.
        """
        logger.info("Analyzing model performance")
        
        # Simple performance test (in practice, paper uses extensive benchmarks)
        test_prompts = [
            "The capital of France is",
            "Explain quantum computing in simple terms:",
            "Write a short poem about artificial intelligence:",
            "What is the largest planet in our solar system?",
            "Describe the process of photosynthesis:"
        ]
        
        performance_metrics = {
            "response_lengths": [],
            "generation_times": [],
            "coherence_scores": []  # Simplified metric
        }
        
        import time
        
        for prompt in test_prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            
            start_time = time.time()
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=100,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            generation_time = time.time() - start_time
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            response_length = len(response.split())
            
            # Words per second (a speed measure, not a measure of coherence)
            coherence_score = response_length / max(generation_time, 0.001)
            
            performance_metrics["response_lengths"].append(response_length)
            performance_metrics["generation_times"].append(generation_time)
            performance_metrics["coherence_scores"].append(coherence_score)
        
        results = {
            "avg_response_length": np.mean(performance_metrics["response_lengths"]),
            "avg_generation_time": np.mean(performance_metrics["generation_times"]),
            "avg_coherence_score": np.mean(performance_metrics["coherence_scores"]),
            "std_response_length": np.std(performance_metrics["response_lengths"]),
            "std_generation_time": np.std(performance_metrics["generation_times"])
        }
        
        return results
    
    def compare_with_paper_results(self, experiment_results: Dict[str, Any]):
        """
        Compare implementation results with paper's reported results.
        
        Paper reports specific memory savings and performance metrics.
        """
        logger.info("Comparing results with QLoRA paper claims...")
        
        # Values stated in the paper
        paper_claims = {
            "memory_reduction_65b": 16.3,  # Finetuning a 65B model: >780GB -> <48GB
            "double_quant_bits_per_param": 0.373
        }
        
        print("\n" + "="*60)
        print("QLORA PAPER IMPLEMENTATION RESULTS")
        print("="*60)
        
        # Memory analysis comparison
        if "memory_analysis" in experiment_results:
            memory_results = experiment_results["memory_analysis"]
            print(f"\nMemory Analysis:")
            print(f"  Our memory reduction: {memory_results['memory_reduction_factor']:.1f}x")
            print(f"  Paper's 65B reduction: {paper_claims['memory_reduction_65b']:.1f}x (finetuning memory, not weights only)")
            print(f"  Model memory: {memory_results['actual_model_memory_mb']:.2f} MB")
        
        # NF4 quantization comparison
        if "nf4_analysis" in experiment_results:
            nf4_results = experiment_results["nf4_analysis"]
            print(f"\nNF4 Quantization:")
            print(f"  Our NF4 improvement: {nf4_results['nf4_improvement']:.2f}x")
            print(f"  NF4 error: {nf4_results['nf4_quantization_error']:.6f}")
        
        # Double quantization comparison
        if "double_quant_analysis" in experiment_results:
            dq_results = experiment_results["double_quant_analysis"]
            print(f"\nDouble Quantization:")
            print(f"  Our memory savings: {dq_results['memory_savings_mb']:.2f} MB")
            print(f"  Savings percentage: {dq_results['savings_percentage']:.1f}%")
            print(f"  Savings per parameter: {dq_results['savings_bits_per_param']:.3f} bits "
                  f"(paper: {paper_claims['double_quant_bits_per_param']:.3f})")
        
        # Performance analysis
        if "performance_analysis" in experiment_results:
            perf_results = experiment_results["performance_analysis"]
            print(f"\nPerformance Analysis:")
            print(f"  Avg response length: {perf_results['avg_response_length']:.1f} words")
            print(f"  Avg generation time: {perf_results['avg_generation_time']:.3f}s")
            print(f"  Words per second: {perf_results['avg_coherence_score']:.2f}")
        
        print("="*60)
    
    def save_paper_reproduction(self, output_dir: str):
        """Save complete paper reproduction results."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        self.model.save_pretrained(output_path / "qlora_model")
        self.tokenizer.save_pretrained(output_path / "qlora_model")
        
        # Save reproduction metadata
        metadata = {
            "paper_title": "QLoRA: Efficient Finetuning of Quantized LLMs",
            "paper_authors": "Dettmers et al.",
            "paper_year": 2023,
            "paper_url": "https://arxiv.org/abs/2305.14314",
            "implementation_config": {
                "model_name": self.model_name,
                "quantization_config": str(self.quantization_config),
                "lora_config": str(self.lora_config)
            },
            "reproduction_results": self.paper_results
        }
        
        with open(output_path / "paper_reproduction.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Paper reproduction saved to {output_path}")

def main():
    """
    Main function demonstrating the QLoRA building blocks.
    """
    print("QLoRA Paper Implementation - Building Blocks")
    print("Paper: Dettmers et al. (2023) - QLoRA: Efficient Finetuning of Quantized LLMs")
    print("="*80)
    
    # Initialize implementation
    qlora_impl = QLoRAPaperImplementation(
        model_name="facebook/opt-350m",  # Smaller model for demo
        use_paper_config=True
    )
    
    # Load model with paper's exact configuration
    model, tokenizer = qlora_impl.load_model_paper_style()
    
    # Run all paper experiments
    experiment_results = qlora_impl.run_paper_experiments()
    
    # Compare with paper's results
    qlora_impl.compare_with_paper_results(experiment_results)
    
    # Save reproduction
    qlora_impl.save_paper_reproduction("./paper_reproductions/qlora")
    
    print("\nQLoRA demonstration completed!")
    print("Shown:")
    print("✓ 4-bit NormalFloat (NF4) quantization")
    print("✓ Double quantization for memory efficiency")
    print("✓ LoRA adapters for parameter-efficient fine-tuning")
    print("✓ Memory usage analysis")

if __name__ == "__main__":
    main()