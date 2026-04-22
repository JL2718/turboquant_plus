import numpy as np
import sys
import os
import torch
import time
import json
from typing import Optional, List
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.insert(0, os.getcwd())

from experiment.layers.normalize import NormalizeLayer
from experiment.layers.rotate import RotateLayer
from experiment.layers.fixed_gaussian import FixedGaussianLayer
from experiment.layers.lloyd_max import LloydMaxLayer
from experiment.layers.boq import BOQLayer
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

# --- Information Theory Metrics ---
def calculate_information_loss(original, reconstructed):
    orig_flat = original.flatten()
    recon_flat = reconstructed.flatten()
    if len(orig_flat) > 5000:
        idx = np.random.choice(len(orig_flat), 5000, replace=False)
        orig_flat, recon_flat = orig_flat[idx], recon_flat[idx]
    rho = np.corrcoef(orig_flat, recon_flat)[0, 1]
    return float(1.0 - (np.clip(rho, -1, 1)**2))

# --- Utility Functions ---
def get_real_k_cache():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    inputs = tokenizer("Benchmarking rate-distortion frontiers.", return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_layers = [layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv]
    return k_layers[0]

def get_pipelines(d, bit_width):
    # 1. TurboQuant (Baseline)
    tq_s1 = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width-1)])
    tq_s2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_s1, tq_s2)

    # 2. FastRot-Mean (The strong contender)
    fastrot_mean = QuantizationPipeline([NormalizeLayer(), FastRotateLayer(d=d, seed=42), LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    # 3. FastRot-BOQ (The Hybrid: Rotation + SMSR)
    fastrot_boq = QuantizationPipeline([NormalizeLayer(), FastRotateLayer(d=d, seed=42), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    # 4. BOQ (Bias-Optimal: NoRot + SMSR + Channel Scaling)
    boq_full = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    # 5. BOQ-Lite (Bias-Optimal: NoRot + SMSR, No scaling)
    boq_lite = QuantizationPipeline([NormalizeLayer(), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    return {
        "TurboQuant (Base)": tq_pipe,
        "FastRot-Mean": fastrot_mean,
        "FastRot-BOQ (Hybrid)": fastrot_boq,
        "BOQ (Full)": boq_full,
        "BOQ-Lite": boq_lite
    }

def calculate_pipeline_bpw(name, d, batch_size, bit_width):
    if "TurboQuant" in name: return float(bit_width + 64/d)
    elif "BOQ (Full)" in name: return float(bit_width + 32/d + 32/batch_size)
    elif "BOQ-Lite" in name or "FastRot" in name or "PolarQuant" in name: return float(bit_width + 32/d)
    else: return float(bit_width)

def run_benchmarks():
    bit_widths = [2, 3, 4, 5, 6, 7, 8]
    k_real = get_real_k_cache() 
    num_heads, seq_len, head_dim = k_real.shape
    x_real = k_real.reshape(-1, head_dim).astype(np.float32)
    x_real /= (np.linalg.norm(x_real, axis=1, keepdims=True) + 1e-10)
    batch_size = x_real.shape[0]

    all_results = []
    print("\n" + "="*140)
    print(f"{'METHOD COMPARISON (Real K-Cache, d='+str(head_dim)+')':<35} | {'Bits':<4} | {'MSE':<12} | {'BPW':<8} | {'Info Loss':<8}")
    print("="*140)

    for b in bit_widths:
        pipelines = get_pipelines(head_dim, b)
        for name, pipe in pipelines.items():
            res = pipe.run_full_cycle(x_real)
            mse_val = float(res['mse'])
            bpw = float(calculate_pipeline_bpw(name, head_dim, batch_size, b))
            loss = calculate_information_loss(x_real, res['reconstructed'])
            print(f"{name:<35} | {b:<4} | {mse_val:.10f} | {bpw:.4f} | {loss:.6f}")
            all_results.append({'method': name, 'bits': b, 'mse': mse_val, 'bpw': bpw, 'loss': loss})
        print("-" * 140)

    with open("analysis/benchmark_results.json", "w") as f:
        json.dump(all_results, f)

if __name__ == "__main__":
    run_benchmarks()
