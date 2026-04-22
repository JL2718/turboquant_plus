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
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.reshape import ReshapeLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline
from experiment.rotation import random_rotation_fast, apply_fast_rotation_batch
from experiment.core.types import NormalizedVector, RotatedVector, BaseData, FloatVector
from experiment.core.interfaces import ILayer
from experiment.core.centroids import arithmetic_mean, smsr_centroid, rms_centroid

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
    def get_metadata_bits(self, d: int, n: int) -> int: return 0
    def get_name(self): return "FastRot"

# --- Theory Metrics ---
def calculate_theory_metrics(original, reconstructed, bpw):
    mse = np.mean((original - reconstructed)**2)
    var = np.var(original)
    if mse <= 1e-18: recovered_bits = bpw
    else: recovered_bits = 0.5 * np.log2(var / (mse + 1e-18))
    deficit = bpw - recovered_bits
    return float(recovered_bits), float(deficit)

# --- Updated Data Extraction ---
def get_kv_batch_global():
    print(f"Loading {MODEL_NAME} for Global Extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    inputs = tokenizer("Quantitative analysis of model-baked structural priors.", return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_all = np.stack([layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv])
    # (num_layers, num_heads, seq_len, head_dim)
    return k_all

def get_pipelines(d, n_total, b):
    # 1. TurboQuant Baseline (SOLID)
    tq_s1 = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d_original=d, bit_width=b-1)])
    tq_s2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_s1, tq_s2, name="TurboQuant-Orig")

    # 2. KMeans [Mean] (Standard L2)
    km_mean = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), KMeansLayer(bit_width=b, centroid_func=arithmetic_mean)], name="KMeans-Mean")
    
    # 3. KMeans [SMSR] (Bias-Optimal)
    km_smsr = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), KMeansLayer(bit_width=b, centroid_func=smsr_centroid)], name="KMeans-SMSR")
    
    # 4. FastRot + KMeans [SMSR] (Hybrid)
    hybrid = QuantizationPipeline([NormalizeLayer(), FastRotateLayer(d=d, seed=42), KMeansLayer(bit_width=b, centroid_func=smsr_centroid)], name="Hybrid-SMSR")

    return [tq_pipe, km_mean, km_smsr, hybrid]

def run_global_benchmarks():
    bit_widths = [2, 4, 6]
    k_all = get_kv_batch_global()
    num_layers, num_heads, seq_len, head_dim = k_all.shape
    X_global = k_all.transpose(1, 0, 2, 3).reshape(num_heads, -1, head_dim)
    total_n = num_layers * seq_len
    
    print("\n" + "="*160)
    print(f"{'METHOD COMPARISON (Global-Head Batching, d='+str(head_dim)+', n='+str(total_n)+')':<55} | {'Bits':<4} | {'MSE':<12} | {'BPW':<8} | {'Recovered':<10} | {'Deficit':<8}")
    print("="*160)

    for b in bit_widths:
        # Typical Uniform
        X_flat = X_global.reshape(-1, head_dim)
        X_flat_norm = X_flat / (np.linalg.norm(X_flat, axis=1, keepdims=True) + 1e-10)
        typ = TypicalUniformQuant(bit_width=b)
        idx, mn, mx = typ.quantize(X_flat_norm)
        recon_typ = typ.dequantize(idx, mn, mx)
        mse_typ = float(np.mean((X_flat_norm - recon_typ)**2))
        bpw_typ = float(typ.get_bpw(head_dim, X_flat_norm.shape[0]))
        rec_typ, def_typ = calculate_theory_metrics(X_flat_norm, recon_typ, bpw_typ)
        print(f"{'Typical Uniform (Per-Vector)':<55} | {b:<4} | {mse_typ:.10f} | {bpw_typ:.4f} | {rec_typ:<10.4f} | {def_typ:.4f}")

        pipelines = get_pipelines(head_dim, total_n, b)
        for pipe in pipelines:
            recons = []
            for h in range(num_heads):
                head_data = X_global[h]
                head_data_norm = head_data / (np.linalg.norm(head_data, axis=1, keepdims=True) + 1e-10)
                res = pipe.run_full_cycle(head_data_norm)
                recons.append(res['reconstructed'])
            
            X_hat = np.stack(recons)
            X_ref = X_global / (np.linalg.norm(X_global, axis=2, keepdims=True) + 1e-10)
            mse_val = float(np.mean((X_ref - X_hat)**2))
            
            # Use bpw from the last run_full_cycle (it's consistent for the global batch)
            bpw = res['bpw']
            rec, dfc = calculate_theory_metrics(X_ref, X_hat, bpw)
            
            method_name = f"{pipe.name} ({pipe.get_method_string()})"
            print(f"{method_name:<55} | {b:<4} | {mse_val:.10f} | {bpw:.4f} | {rec:<10.4f} | {dfc:.4f}")
        print("-" * 160)

if __name__ == "__main__":
    run_global_benchmarks()
