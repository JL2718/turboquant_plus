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
from experiment.layers.kmeans import KMeansLayer
from experiment.layers.uniform import UniformQuantizerLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.reshape import ReshapeLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline
from experiment.rotation import random_rotation_fast, apply_fast_rotation_batch
from experiment.core.types import NormalizedVector, RotatedVector, BaseData, FloatVector
from experiment.core.interfaces import ILayer
from experiment.core.centroids import arithmetic_mean, smsr_centroid

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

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
    def get_metadata_bits(self, d: int, n: int) -> int: return 0
    def get_name(self): return "FastRot"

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
        return self.bit_width + 32/d # 2x 16-bit metadata per vector

# --- Theory Metrics ---
def calculate_theory_metrics(original, reconstructed, bpw):
    mse = np.mean((original - reconstructed)**2)
    var = np.var(original)
    if mse <= 1e-18: recovered_bits = bpw
    else: recovered_bits = 0.5 * np.log2(var / (mse + 1e-18))
    deficit = bpw - recovered_bits
    return float(recovered_bits), float(deficit)

# --- Updated Data Extraction ---
def get_kv_batch_global(batch_size=256):
    print(f"Loading {MODEL_NAME} for Global Extraction (n={batch_size})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    prompt = "Theoretical physics explore the fundamental nature of the universe using mathematics." * 10
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_all = np.stack([layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv])
    num_layers, num_heads, seq_len, head_dim = k_all.shape
    X_global = k_all.transpose(1, 0, 2, 3).reshape(num_heads, -1, head_dim)
    X = X_global[0]
    if X.shape[0] < batch_size:
        X = np.tile(X, (batch_size // X.shape[0] + 1, 1))
    return X[:batch_size]

def get_pipelines(d, n_total, b):
    # 1. TurboQuant Baseline
    tq_s1 = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d_original=d, bit_width=b-1)])
    tq_s2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_s1, tq_s2, name="TurboQuant-Orig")

    # 2. KMeans-SMSR (BOQ Final)
    km_smsr = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), KMeansLayer(bit_width=b, centroid_func=smsr_centroid)], name="BOQ-SMSR")
    
    # 3. Hybrid-SMSR
    hybrid = QuantizationPipeline([NormalizeLayer(), FastRotateLayer(d=d, seed=42), KMeansLayer(bit_width=b, centroid_func=smsr_centroid)], name="Hybrid-SMSR")

    # 4. Uniform-Mean (norm -> uniform -> mean)
    uni_mean = QuantizationPipeline([NormalizeLayer(), UniformQuantizerLayer(bit_width=b, use_bin_mean=True)], name="Uniform-Mean")
    
    # 5. Uniform-Mid (Midpoint estimator baseline)
    uni_mid = QuantizationPipeline([NormalizeLayer(), UniformQuantizerLayer(bit_width=b, use_bin_mean=False)], name="Uniform-Mid")

    return [tq_pipe, km_smsr, hybrid, uni_mean, uni_mid]

def run_global_benchmarks():
    bit_widths = [1, 2, 3, 4, 5, 6, 7, 8]
    X = get_kv_batch_global(batch_size=256)
    n, d = X.shape
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    
    print("\n" + "="*160)
    print(f"{'METHOD COMPARISON (Global Batching, d='+str(d)+', n='+str(n)+')':<55} | {'Bits':<4} | {'MSE':<12} | {'BPW':<8} | {'Recovered':<10} | {'Deficit':<8}")
    print("="*160)

    all_results = []
    for b in bit_widths:
        pipelines = get_pipelines(d, n, b)
        for pipe in pipelines:
            res = pipe.run_full_cycle(X_norm)
            rec, dfc = calculate_theory_metrics(X_norm, res['reconstructed'], res['bpw'])
            method_name = f"{pipe.name}"
            print(f"{method_name:<55} | {b:<4} | {res['mse']:.10f} | {res['bpw']:.4f} | {rec:<10.4f} | {dfc:.4f}")
            all_results.append({'method': method_name, 'bits': b, 'mse': float(res['mse']), 'bpw': float(res['bpw']), 'recovered': rec, 'deficit': dfc})
        print("-" * 160)

    with open("analysis/benchmark_results_expanded.json", "w") as f:
        json.dump(all_results, f)

if __name__ == "__main__":
    run_global_benchmarks()
