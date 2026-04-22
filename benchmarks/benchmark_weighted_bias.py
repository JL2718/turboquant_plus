import numpy as np
import sys
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.insert(0, os.getcwd())

from experiment.layers.normalize import NormalizeLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.lloyd_max import LloydMaxLayer
from experiment.layers.weighted_lloyd import WeightedLloydMaxLayer
from experiment.pipelines.pipeline import QuantizationPipeline

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def kl_divergence(p, q):
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    return np.sum(p * np.log(p / q), axis=-1)

def get_real_k_cache():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    inputs = tokenizer("The attention mechanism is sensitive to bias in high-magnitude keys.", return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    # DynamicCache handling
    k_layers = [layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv]
    return k_layers[0]

def run_benchmark():
    k_raw = get_real_k_cache()
    num_heads, seq_len, head_dim = k_raw.shape
    x_real = k_raw.reshape(-1, head_dim)
    x_real /= (np.linalg.norm(x_real, axis=1, keepdims=True) + 1e-10)
    
    # Generate random queries
    rng = np.random.default_rng(42)
    Q = rng.standard_normal((num_heads, head_dim)).astype(np.float32)
    Q /= (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-10)
    
    K_ref = x_real.reshape(num_heads, seq_len, head_dim)
    true_scores = np.einsum('hd,hsd->hs', Q, K_ref) / np.sqrt(head_dim)
    true_attn = softmax(true_scores)

    bit_width = 4
    
    pipelines = {
        "DMQ (Unweighted Mean)": QuantizationPipeline([
            ChannelScaleLayer(), NormalizeLayer(), 
            LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
        ]),
        "MW-DMQ (Weighted p=1)": QuantizationPipeline([
            ChannelScaleLayer(), NormalizeLayer(), 
            WeightedLloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42, power=1.0)
        ]),
        "MW-DMQ (Weighted p=2)": QuantizationPipeline([
            ChannelScaleLayer(), NormalizeLayer(), 
            WeightedLloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42, power=2.0)
        ])
    }

    print("\n" + "="*80)
    print(f"BIAS-OPTIMIZATION BENCHMARK: Weighted vs Unweighted Centroids")
    print(f"Goal: Does biasing centroids towards high-magnitude values improve Attention?")
    print("="*80)
    print(f"{'Method':<25} | {'MSE':<12} | {'IP MAE':<10} | {'Attn KL':<10}")
    print("-" * 80)

    for name, pipe in pipelines.items():
        compressed = pipe.quantize(x_real)
        recon = pipe.dequantize(compressed)
        
        mse = np.mean((x_real - recon)**2)
        
        K_hat = recon.reshape(num_heads, seq_len, head_dim)
        comp_scores = np.einsum('hd,hsd->hs', Q, K_hat) / np.sqrt(head_dim)
        comp_attn = softmax(comp_scores)
        
        ip_mae = np.mean(np.abs(true_scores - comp_scores))
        kl = np.mean(kl_divergence(true_attn, comp_attn))
        
        print(f"{name:<25} | {mse:.10f} | {ip_mae:.6f} | {kl:.10f}")

    print("="*80)

if __name__ == "__main__":
    run_benchmark()
