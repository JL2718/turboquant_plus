"""Compare Typical Uniform, TurboQuant, and Experiment Iteration 51 on real KV cache tensors."""

import sys
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add parent dir for imports
sys.path.insert(0, ".")
from turboquant.turboquant import TurboQuantMSE as TQ_Base
from experiment.biased_dequant import BiasedDequant as TQ_Exp_NoRot

MODEL_NAME = "Qwen/Qwen2.5-0.5B"  # Smaller model for faster validation

class Typical4BitQuant:
    def __init__(self, bit_width=4):
        self.bit_width = bit_width
        self.n_levels = 1 << bit_width
    def quantize(self, x):
        min_vals = x.min(axis=1, keepdims=True)
        max_vals = x.max(axis=1, keepdims=True)
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1.0
        x_scaled = (x - min_vals) / range_vals * (self.n_levels - 1)
        indices = np.round(x_scaled).astype(np.int32)
        indices = np.clip(indices, 0, self.n_levels - 1)
        return indices, min_vals, max_vals
    def dequantize(self, indices, min_vals, max_vals):
        range_vals = max_vals - min_vals
        x_hat = indices.astype(np.float32) / (self.n_levels - 1) * range_vals + min_vals
        return x_hat

def extract_kv_cache(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_tensors = []
    for layer_kv in past_kv:
        k_tensors.append(layer_kv[0].squeeze(0).numpy())
    return np.stack(k_tensors)

def main():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    model.eval()

    prompt = "Explain the concept of quantum entanglement and its implications for faster-than-light communication in three detailed paragraphs."
    print(f"Extracting K cache for prompt...")
    k_cache = extract_kv_cache(model, tokenizer, prompt)
    # k_cache shape: (num_layers, num_kv_heads, seq_len, head_dim)
    num_layers, num_heads, seq_len, head_dim = k_cache.shape
    
    # Reshape to (N, head_dim) for batch quantization
    X = k_cache.reshape(-1, head_dim).astype(np.float32)
    
    # Clean any nans or infs
    if not np.all(np.isfinite(X)):
        print("  Warning: non-finite values found in K cache. Cleaning...")
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)

    print(f"Captured {X.shape[0]} K-vectors of dimension {head_dim}")
    print(f"  Value range: [{X.min():.4f}, {X.max():.4f}]")
    print(f"  Mean:        {X.mean():.6f}")
    print(f"  Std:         {X.std():.6f}")
    
    # Normalize each row (standard practice for these benchmarks)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    print(f"  Normalized. New range: [{X.min():.4f}, {X.max():.4f}]")

    bit_width = 4
    
    # 1. Typical 4-bit Uniform
    typ = Typical4BitQuant(bit_width=bit_width)
    indices, mn, mx = typ.quantize(X)
    x_hat_typ = typ.dequantize(indices, mn, mx)
    mse_typ = np.mean((X - x_hat_typ)**2)

    # 2. TurboQuant (Baseline)
    tq = TQ_Base(d=head_dim, bit_width=bit_width, seed=42)
    indices, norms = tq.quantize(X)
    x_hat_tq = tq.dequantize(indices, norms)
    mse_tq = np.mean((X - x_hat_tq)**2)

    # 3. Experiment (Iteration 51)
    exp = TQ_Exp_NoRot(d=head_dim, bit_width=bit_width, seed=42)
    indices, norms, bin_means, scales = exp.quantize(X)
    x_hat_exp = exp.dequantize(indices, norms, bin_means, scales)
    mse_exp = np.mean((X - x_hat_exp)**2)

    print("\n" + "="*50)
    print(f"REAL MODEL VALIDATION ({MODEL_NAME})")
    print(f"Method: 4-bit, d={head_dim}")
    print("="*50)
    print(f"{'Method':<25} | {'MSE':<12} | {'Ratio':<10}")
    print("-" * 50)
    print(f"{'Typical 4-bit Uniform':<25} | {mse_typ:.10f} | {mse_typ/mse_tq:.4f}")
    print(f"{'TurboQuant (Baseline)':<25} | {mse_tq:.10f} | {mse_tq/mse_tq:.4f}")
    print(f"{'Experiment Iter 51':<25} | {mse_exp:.10f} | {mse_exp/mse_tq:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
