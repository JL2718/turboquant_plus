import numpy as np
import sys
import os
import torch
import time
from typing import Optional, List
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
from experiment.rotation import random_rotation_fast, apply_fast_rotation_batch
from experiment.core.types import NormalizedVector, RotatedVector, BaseData
from experiment.core.interfaces import ILayer

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

# --- Baseline Quantizer ---
class TypicalUniformQuant:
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
    def get_bpw(self, d, batch_size):
        return self.bit_width + 64/d

# --- New SOLID Layers ---
class FastRotateLayer(ILayer[NormalizedVector, RotatedVector]):
    def __init__(self, d: int, seed: int = 42):
        self.d = d
        rng = np.random.default_rng(seed)
        self.s1, self.s2, self.padded_d = random_rotation_fast(d, rng)
    def forward(self, x: NormalizedVector) -> RotatedVector:
        rotated_data = apply_fast_rotation_batch(x.data, self.s1, self.s2, self.padded_d)
        return RotatedVector(data=rotated_data, rotation_matrix=None)
    def backward(self, y: RotatedVector, trace: Optional[List[BaseData]] = None) -> NormalizedVector:
        batch, d_p = y.data.shape[0], self.padded_d
        orig = np.zeros((batch, d_p))
        orig[:, :self.d] = y.data
        orig *= self.s2[np.newaxis, :]
        n = d_p
        h = 1
        while h < n:
            reshaped = orig.reshape(batch, n // (h * 2), 2, h)
            a, b = reshaped[:, :, 0, :].copy(), reshaped[:, :, 1, :].copy()
            reshaped[:, :, 0, :], reshaped[:, :, 1, :] = a + b, a - b
            orig, h = reshaped.reshape(batch, n), h * 2
        orig /= np.sqrt(n)
        orig *= self.s1[np.newaxis, :]
        return NormalizedVector(data=orig[:, :self.d], norms=None)

# --- Utility Functions ---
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
    return k_layers[0]

def get_pipelines(d, bit_width):
    # 1. TurboQuant (Alg 2)
    tq_stage1 = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width-1)])
    tq_stage2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_stage1, tq_stage2)

    # 2. PolarQuant (Alg 1)
    pq_pipe = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width)])

    # 3. Iteration 51 (NoRot)
    iter51_pipe = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    # 4. Rotor-style
    rotor_pipe = QuantizationPipeline([NormalizeLayer(), FastRotateLayer(d=d, seed=42), LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    return {"TurboQuant (Alg 2)": tq_pipe, "PolarQuant (Alg 1)": pq_pipe, "Iter 51 (NoRot)": iter51_pipe, "Rotor-style (FastRot)": rotor_pipe}

def calculate_pipeline_bpw(name, d, batch_size, bit_width):
    if "TurboQuant" in name: return bit_width + 64/d
    elif "Iter 51" in name: return bit_width + 32/d + 32/batch_size
    elif "PolarQuant" in name or "Rotor" in name: return bit_width + 32/d
    else: return bit_width

# --- Main Benchmark ---
def run_benchmarks(bit_widths=[2, 3, 4, 5, 6, 7, 8]):
    d = 1536
    rng = np.random.default_rng(42)
    
    # 1. SYNTHETIC
    print("\n" + "="*110)
    print(f"{'PHASE 1: SYNTHETIC DATA (d='+str(d)+')':<40} | {'Bits':<6} | {'MSE':<12} | {'BPW':<8}")
    print("="*110)
    n_samples = 200
    x_syn = rng.standard_normal((n_samples, d))
    outliers = rng.standard_normal((n_samples, d)) * 10.0
    mask = rng.choice([0, 1], size=(n_samples, d), p=[0.95, 0.05])
    x_syn = (x_syn * (1 - mask) + outliers * mask)
    x_syn /= np.linalg.norm(x_syn, axis=1, keepdims=True)

    for b in bit_widths:
        typ = TypicalUniformQuant(bit_width=b)
        idx, mn, mx = typ.quantize(x_syn)
        mse_typ = np.mean((x_syn - typ.dequantize(idx, mn, mx))**2)
        print(f"{'Typical Uniform':<40} | {b:<6} | {mse_typ:.10f} | {typ.get_bpw(d, n_samples):.4f}")

        pipelines = get_pipelines(d, b)
        for name, pipe in pipelines.items():
            res = pipe.run_full_cycle(x_syn)
            bpw = calculate_pipeline_bpw(name, d, n_samples, b)
            print(f"{name:<40} | {b:<6} | {res['mse']:.10f} | {bpw:.4f}")
        print("-" * 110)

    # 2. REAL MODEL
    print("\n" + "="*110)
    print(f"{'PHASE 2: REAL QWEN2.5 K-CACHE':<40} | {'Bits':<6} | {'MSE':<12} | {'BPW':<8}")
    print("="*110)
    k_real = get_real_k_cache() 
    num_heads, seq_len, head_dim = k_real.shape
    x_real = k_real.reshape(-1, head_dim).astype(np.float32)
    x_real /= (np.linalg.norm(x_real, axis=1, keepdims=True) + 1e-10)
    batch_real = x_real.shape[0]

    for b in bit_widths:
        typ_real = TypicalUniformQuant(bit_width=b)
        idx, mn, mx = typ_real.quantize(x_real)
        mse_typ_real = np.mean((x_real - typ_real.dequantize(idx, mn, mx))**2)
        print(f"{'Typical Uniform':<40} | {b:<6} | {mse_typ_real:.10f} | {typ_real.get_bpw(head_dim, batch_real):.4f}")

        pipelines_real = get_pipelines(head_dim, b)
        for name, pipe in pipelines_real.items():
            res = pipe.run_full_cycle(x_real)
            bpw = calculate_pipeline_bpw(name, head_dim, batch_real, b)
            print(f"{name:<40} | {b:<6} | {res['mse']:.10f} | {bpw:.4f}")
        print("-" * 110)

if __name__ == "__main__":
    run_benchmarks(bit_widths=[2, 3, 4, 5, 6, 7, 8])
