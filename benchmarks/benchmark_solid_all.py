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
from experiment.layers.reshape import ReshapeLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline
from experiment.rotation import random_rotation_fast, apply_fast_rotation_batch
from experiment.core.types import NormalizedVector, RotatedVector, BaseData, FloatVector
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
    def get_metadata_bits(self, d: int, n: int) -> int:
        return 0

# --- Theory Metrics ---
def calculate_theory_metrics(original, reconstructed, bpw):
    mse = np.mean((original - reconstructed)**2)
    var = np.var(original)
    if mse <= 1e-18: recovered_bits = bpw
    else: recovered_bits = 0.5 * np.log2(var / (mse + 1e-18))
    deficit = bpw - recovered_bits
    return float(recovered_bits), float(deficit)

# --- Updated Data Extraction ---
def get_kv_batch(batch_size=64):
    print(f"Loading {MODEL_NAME} for extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    inputs = tokenizer("Final BPW verification.", return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_layers = [layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv]
    k_first = k_layers[0]
    head_dim = k_first.shape[-1]
    X = k_first.reshape(-1, head_dim)
    if X.shape[0] < batch_size:
        X = np.tile(X, (batch_size // X.shape[0] + 1, 1))
    return X[:batch_size]

def get_pipelines(d, n, bit_width):
    # 1. TurboQuant (Baseline)
    tq_stage1 = QuantizationPipeline([
        NormalizeLayer(), 
        RotateLayer(d=d, seed=42), 
        ReshapeLayer(target_shape=(-1,)),
        FixedGaussianLayer(d_original=d, bit_width=bit_width - 1),
        ReshapeLayer(target_shape=(n, d))
    ])
    tq_stage2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_stage1, tq_stage2)
    
    # 2. BOQ (NoRot)
    boq_norot = QuantizationPipeline([
        ChannelScaleLayer(), 
        NormalizeLayer(), 
        ReshapeLayer(target_shape=(-1,)),
        BOQLayer(bit_width=bit_width, seed=42),
        ReshapeLayer(target_shape=(n, d))
    ])
    
    # 3. FastRot -> BOQ
    fastrot_boq = QuantizationPipeline([
        NormalizeLayer(), 
        FastRotateLayer(d=d, seed=42), 
        ReshapeLayer(target_shape=(-1,)),
        BOQLayer(bit_width=bit_width, seed=42),
        ReshapeLayer(target_shape=(n, d))
    ])

    return {
        "TurboQuant (Base)": tq_pipe,
        "BOQ (NoRot)": boq_norot,
        "FastRot -> BOQ": fastrot_boq
    }

def run_benchmarks():
    bit_widths = [2, 4, 6]
    X = get_kv_batch(batch_size=64)
    n, d = X.shape
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    
    print("\n" + "="*145)
    print(f"{'BATCH COMPARISON (d='+str(d)+', n='+str(n)+')':<45} | {'Bits':<4} | {'MSE':<12} | {'BPW':<8} | {'Recovered':<10} | {'Deficit':<8}")
    print("="*145)

    all_results = []
    for b in bit_widths:
        typ = TypicalUniformQuant(bit_width=b)
        idx, mn, mx = typ.quantize(X_norm)
        recon_typ = typ.dequantize(idx, mn, mx)
        mse_typ = float(np.mean((X_norm - recon_typ)**2))
        bpw_typ = float(typ.get_bpw(d, n))
        rec_typ, def_typ = calculate_theory_metrics(X_norm, recon_typ, bpw_typ)
        print(f"{'Typical Uniform (Per-Vector)':<45} | {b:<4} | {mse_typ:.10f} | {bpw_typ:.4f} | {rec_typ:<10.4f} | {def_typ:.4f}")

        pipelines = get_pipelines(d, n, b)
        for name, pipe in pipelines.items():
            res = pipe.run_full_cycle(X_norm)
            rec, dfc = calculate_theory_metrics(X_norm, res['reconstructed'], res['bpw'])
            print(f"{name:<45} | {b:<4} | {res['mse']:.10f} | {res['bpw']:.4f} | {rec:<10.4f} | {dfc:.4f}")
            all_results.append({'method': name, 'bits': b, 'mse': res['mse'], 'bpw': res['bpw'], 'recovered': rec, 'deficit': dfc})
        print("-" * 145)

if __name__ == "__main__":
    run_benchmarks()
