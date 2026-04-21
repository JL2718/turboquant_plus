import numpy as np
import sys
import os
import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.insert(0, os.getcwd())

from experiment.layers.normalize import NormalizeLayer
from experiment.layers.rotate import RotateLayer
from experiment.layers.fixed_gaussian import FixedGaussianLayer
from experiment.layers.lloyd_max import LloydMaxLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

# --- Baseline Quantizer ---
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

# --- Utility Functions ---
def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

def kl_divergence(p, q):
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    return np.sum(p * np.log(p / q), axis=-1)

def get_real_k_cache():
    print(f"Loading {MODEL_NAME} for real data extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    prompt = "Transformers are a type of neural network architecture that have transformed NLP."
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_layers = [layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv]
    return k_layers[0] # Return first layer

# --- Pipeline Definitions ---
def get_pipelines(d, bit_width):
    # 1. TurboQuant (Algorithm 2) - SOLID Equivalence
    tq_stage1 = QuantizationPipeline([
        NormalizeLayer(),
        RotateLayer(d=d, seed=42),
        FixedGaussianLayer(d=d, bit_width=bit_width - 1)
    ])
    tq_stage2 = QuantizationPipeline([
        QJLLayer(d=d, seed=42 + 1000)
    ])
    tq_pipeline = TwoStagePipeline(tq_stage1, tq_stage2)

    # 2. Iteration 51 (Advanced No-Rotation)
    iter51_pipeline = QuantizationPipeline([
        ChannelScaleLayer(),
        NormalizeLayer(),
        LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
    ])

    # 3. Iteration 51 + Rotation (Hybrid Experiment)
    hybrid_pipeline = QuantizationPipeline([
        ChannelScaleLayer(),
        NormalizeLayer(),
        RotateLayer(d=d, seed=42),
        LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
    ])

    return {
        "TurboQuant (SOLID)": tq_pipeline,
        "Iter 51 (NoRot)": iter51_pipeline,
        "Iter 51 (Hybrid Rot)": hybrid_pipeline
    }

def run_benchmarks():
    d = 1536 # Larger dimension for synthetic
    bit_width = 4
    rng = np.random.default_rng(42)
    
    # --- SYNTHETIC DATA ---
    print("\n" + "="*80)
    print("PHASE 1: SYNTHETIC HEAVY-TAILED DATA")
    print("="*80)
    n_samples = 200
    x_syn = rng.standard_normal((n_samples, d))
    outliers = rng.standard_normal((n_samples, d)) * 10.0
    mask = rng.choice([0, 1], size=(n_samples, d), p=[0.95, 0.05])
    x_syn = x_syn * (1 - mask) + outliers * mask
    x_syn = x_syn / np.linalg.norm(x_syn, axis=1, keepdims=True)

    pipelines = get_pipelines(d, bit_width)
    typ_quant = Typical4BitQuant(bit_width=bit_width)

    # Typical Uniform Baseline
    idx, mn, mx = typ_quant.quantize(x_syn)
    mse_typ = np.mean((x_syn - typ_quant.dequantize(idx, mn, mx))**2)
    print(f"{'Typical 4-bit Uniform':<25} | MSE: {mse_typ:.10f}")

    for name, pipe in pipelines.items():
        res = pipe.run_full_cycle(x_syn)
        print(f"{name:<25} | MSE: {res['mse']:.10f}")

    # --- REAL MODEL DATA ---
    print("\n" + "="*80)
    print("PHASE 2: REAL MODEL K-CACHE DATA")
    print("="*80)
    k_real = get_real_k_cache() # (heads, seq, dim)
    num_heads, seq_len, head_dim = k_real.shape
    x_real = k_real.reshape(-1, head_dim)
    x_real = x_real / (np.linalg.norm(x_real, axis=1, keepdims=True) + 1e-10)

    pipelines_real = get_pipelines(head_dim, bit_width)
    typ_quant_real = Typical4BitQuant(bit_width=bit_width)

    # Typical Uniform Baseline
    idx, mn, mx = typ_quant_real.quantize(x_real)
    mse_typ_real = np.mean((x_real - typ_quant_real.dequantize(idx, mn, mx))**2)
    print(f"{'Typical 4-bit Uniform':<25} | MSE: {mse_typ_real:.10f}")

    for name, pipe in pipelines_real.items():
        res = pipe.run_full_cycle(x_real)
        print(f"{name:<25} | MSE: {res['mse']:.10f}")

    # --- ATTENTION SCORE PRESERVATION ---
    print("\n" + "="*80)
    print("PHASE 3: ATTENTION & INNER PRODUCT PRESERVATION")
    print("="*80)
    # Use real queries for attention test
    Q = rng.standard_normal((num_heads, head_dim)).astype(np.float32)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-10)
    
    K_ref = x_real.reshape(num_heads, seq_len, head_dim)
    true_scores = np.einsum('hd,hsd->hs', Q, K_ref) / np.sqrt(head_dim)
    true_attn = softmax(true_scores)

    for name, pipe in pipelines_real.items():
        compressed = pipe.quantize(x_real)
        recon = pipe.dequantize(compressed)
        K_hat = recon.reshape(num_heads, seq_len, head_dim)
        
        comp_scores = np.einsum('hd,hsd->hs', Q, K_hat) / np.sqrt(head_dim)
        comp_attn = softmax(comp_scores)
        
        ip_mae = np.mean(np.abs(true_scores - comp_scores))
        attn_kl = np.mean(kl_divergence(true_attn, comp_attn))
        
        print(f"{name:<25} | IP MAE: {ip_mae:.6f} | Attn KL: {attn_kl:.8f}")

if __name__ == "__main__":
    run_benchmarks()
