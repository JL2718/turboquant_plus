import numpy as np
import sys
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add parent dir for imports
sys.path.insert(0, ".")
from turboquant.turboquant import TurboQuantMSE as TQ_Base
from experiment.biased_dequant import BiasedDequant as TQ_Exp_NoRot

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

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

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def kl_divergence(p, q):
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    return np.sum(p * np.log(p / q), axis=-1)

def extract_real_data():
    print(f"Loading {MODEL_NAME} for real data extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    
    prompt = "Explain the mechanics of the attention mechanism in transformer models and why the inner product is critical for its performance."
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    
    past_kv = outputs.past_key_values
    
    # Handle DynamicCache (iterable)
    k_layers = []
    for layer_kv in past_kv:
        k_layers.append(layer_kv[0].squeeze(0).numpy().astype(np.float32))
    
    k_tensors = k_layers[0] # Use first layer
    
    # Generate some random queries of same dimension
    head_dim = k_tensors.shape[-1]
    num_heads = k_tensors.shape[0]
    seq_len = k_tensors.shape[1]
    
    rng = np.random.default_rng(42)
    Q = rng.standard_normal((num_heads, head_dim)).astype(np.float32)
    
    return Q, k_tensors

def run_benchmark():
    bit_width = 4
    Q_raw, K_raw = extract_real_data()
    num_heads, head_dim = Q_raw.shape
    seq_len = K_raw.shape[1]
    
    # Flatten heads and sequences for batch processing
    K_flat = K_raw.reshape(-1, head_dim)
    
    # Normalize (standard benchmark practice)
    K_norm = K_flat / (np.linalg.norm(K_flat, axis=1, keepdims=True) + 1e-10)
    K_ref = K_norm.reshape(num_heads, seq_len, head_dim)
    
    # Queries should also be normalized for consistency in attention scores
    Q_norm = Q_raw / (np.linalg.norm(Q_raw, axis=1, keepdims=True) + 1e-10)

    # Calculate True Inner Products (Attention Scores before Softmax)
    # scores shape: (num_heads, seq_len)
    true_scores = np.einsum('hd,hsd->hs', Q_norm, K_ref) / np.sqrt(head_dim)
    true_attn = softmax(true_scores)

    methods = {
        "Typical 4-bit Uniform": Typical4BitQuant(bit_width=bit_width),
        "TurboQuant (Baseline)": TQ_Base(d=head_dim, bit_width=bit_width, seed=42),
        "Experiment Iter 51": TQ_Exp_NoRot(d=head_dim, bit_width=bit_width, seed=42)
    }

    print("\n" + "="*80)
    print(f"INNER PRODUCT & ATTENTION ERROR BENCHMARK (Real Data: {MODEL_NAME})")
    print(f"Config: 4-bit, head_dim={head_dim}, seq_len={seq_len}")
    print("="*80)
    print(f"{'Method':<25} | {'IP MAE':<10} | {'IP MaxErr':<10} | {'Attn KL':<10}")
    print("-" * 80)

    for name, quant in methods.items():
        # Quantize-Dequantize
        if name == "Typical 4-bit Uniform":
            idx, mn, mx = quant.quantize(K_norm)
            K_hat_flat = quant.dequantize(idx, mn, mx)
        elif name == "Experiment Iter 51":
            idx, nrm, bn, scales = quant.quantize(K_norm)
            K_hat_flat = quant.dequantize(idx, nrm, bn, scales)
        else: # TurboQuant
            idx, nrm = quant.quantize(K_norm)
            K_hat_flat = quant.dequantize(idx, nrm)
        
        K_hat = K_hat_flat.reshape(num_heads, seq_len, head_dim)
        
        # Calculate Compressed Inner Products
        comp_scores = np.einsum('hd,hsd->hs', Q_norm, K_hat) / np.sqrt(head_dim)
        comp_attn = softmax(comp_scores)
        
        # Metrics
        ip_errors = np.abs(true_scores - comp_scores)
        mae = np.mean(ip_errors)
        max_err = np.max(ip_errors)
        kl = np.mean(kl_divergence(true_attn, comp_attn))
        
        print(f"{name:<25} | {mae:.6f} | {max_err:.6f} | {kl:.8f}")

    print("="*80)

if __name__ == "__main__":
    run_benchmark()
