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
from experiment.core.types import NormalizedVector, RotatedVector, BaseData, FloatVector
from experiment.core.interfaces import ILayer

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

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
        # 2x 32-bit floats (min/max) per vector
        return self.bit_width + 64/d

# --- Theory Metrics ---
def calculate_theory_metrics(original, reconstructed, bpw):
    mse = np.mean((original - reconstructed)**2)
    var = np.var(original)
    if mse <= 1e-20: recovered_bits = bpw
    else: recovered_bits = 0.5 * np.log2(var / (mse + 1e-20))
    deficit = bpw - recovered_bits
    return float(recovered_bits), float(deficit)

# --- Updated Data Extraction ---
def get_all_k_cache():
    print(f"Loading {MODEL_NAME} for ALL layers extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    prompt = "Exploring the geometric properties of quantization in high-dimensional manifolds."
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_all = np.stack([layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv])
    return k_all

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

def get_pipelines(d, bit_width):
    # 1. TurboQuant (Baseline)
    tq_s1 = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width-1)])
    tq_s2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_s1, tq_s2)
    
    # 2. BOQ (Full NoRot: Channel Scaling + Normalize + SMSR)
    boq_norot = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])
    
    # 3. FastRot -> BOQ (No scaling)
    fastrot_boq = QuantizationPipeline([NormalizeLayer(), FastRotateLayer(d=d, seed=42), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    # 4. Ultimate Hybrid (Channel Scaling + Normalize + FastRot + BOQ)
    hybrid_ult = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), FastRotateLayer(d=d, seed=42), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    return {
        "TurboQuant (Base)": tq_pipe,
        "BOQ (NoRot)": boq_norot,
        "FastRot -> BOQ": fastrot_boq,
        "Hybrid Ultimate": hybrid_ult
    }

def calculate_global_bpw(name, d, total_n, bit_width):
    """Calculates BPW precisely based on layer composition."""
    # Every pipeline has NormalizeLayer (+32/d)
    bpw = bit_width + 32/d
    
    if "TurboQuant" in name:
        # Alg 2 stores a second norm for QJL residual (+32/d)
        bpw += 32/d
    
    if "BOQ" in name or "Hybrid" in name:
        # These use BOQLayer: stores 2^b centroids per head (+ (2^b * 32) / (total_n * d))
        bpw += (1 << bit_width) * 32 / (total_n * d)
        
    if "NoRot" in name or "Ultimate" in name:
        # These use ChannelScaleLayer: stores d scales per head (+ (d * 32) / (total_n * d) = 32/total_n)
        bpw += 32/total_n
        
    return float(bpw)

def run_global_benchmarks():
    k_all = get_all_k_cache()
    num_layers, num_heads, seq_len, head_dim = k_all.shape
    # Batch size per head
    total_n = num_layers * seq_len
    X_global = k_all.transpose(1, 0, 2, 3).reshape(num_heads, -1, head_dim)
    
    bit_widths = [2, 3, 4, 5, 6, 7, 8]
    all_results = []

    print("\n" + "="*145)
    print(f"{'ULTIMATE HYBRID COMPARISON (d='+str(head_dim)+', n='+str(total_n)+')':<45} | {'Bits':<4} | {'MSE':<12} | {'BPW':<8} | {'Recovered':<10} | {'Deficit':<8}")
    print("="*145)

    for b in bit_widths:
        # Typical Uniform (still per-vector)
        X_flat = X_global.reshape(-1, head_dim)
        X_flat_norm = X_flat / (np.linalg.norm(X_flat, axis=1, keepdims=True) + 1e-10)
        typ = TypicalUniformQuant(bit_width=b)
        idx, mn, mx = typ.quantize(X_flat_norm)
        recon_typ = typ.dequantize(idx, mn, mx)
        mse_typ = float(np.mean((X_flat_norm - recon_typ)**2))
        bpw_typ = float(typ.get_bpw(head_dim, X_flat_norm.shape[0]))
        rec_typ, def_typ = calculate_theory_metrics(X_flat_norm, recon_typ, bpw_typ)
        print(f"{'Typical Uniform (Per-Vector)':<45} | {b:<4} | {mse_typ:.10f} | {bpw_typ:.4f} | {rec_typ:<10.4f} | {def_typ:.4f}")
        all_results.append({'method': 'Typical Uniform', 'bits': b, 'mse': mse_typ, 'bpw': bpw_typ, 'recovered': rec_typ, 'deficit': def_typ})

        pipelines = get_pipelines(head_dim, b)
        for name, pipe in pipelines.items():
            recons = []
            for h in range(num_heads):
                head_data_norm = X_global[h] / (np.linalg.norm(X_global[h], axis=1, keepdims=True) + 1e-10)
                res = pipe.run_full_cycle(head_data_norm)
                recons.append(res['reconstructed'])
                
            X_hat_global = np.stack(recons)
            X_ref_global = X_global / (np.linalg.norm(X_global, axis=2, keepdims=True) + 1e-10)
            
            mse_val = float(np.mean((X_ref_global - X_hat_global)**2))
            bpw = float(calculate_global_bpw(name, head_dim, total_n, b))
            rec, dfc = calculate_theory_metrics(X_ref_global, X_hat_global, bpw)
            
            print(f"{name:<45} | {b:<4} | {mse_val:.10f} | {bpw:.4f} | {rec:<10.4f} | {dfc:.4f}")
            all_results.append({'method': name, 'bits': b, 'mse': mse_val, 'bpw': bpw, 'recovered': rec, 'deficit': dfc})
        print("-" * 145)

    with open("analysis/benchmark_results_ultimate.json", "w") as f:
        json.dump(all_results, f)

if __name__ == "__main__":
    run_global_benchmarks()
