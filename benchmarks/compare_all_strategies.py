import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.getcwd())

from turboquant.turboquant import TurboQuantMSE as TQ_Base
from experiment.turboquant import TurboQuantMSE as TQ_Exp_Rot
from experiment.biased_dequant import BiasedDequant as TQ_Exp_NoRot

class Typical4BitQuant:
    """Typical 4-bit uniform quantizer (min-max scaling per vector)."""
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

def run_comparison():
    d = 1536
    bit_width = 4
    rng = np.random.default_rng(42)
    
    # Test Data: Mixture of normals (simulating heavy-tailed KV cache)
    n_samples = 100
    x = rng.standard_normal((n_samples, d))
    outliers = rng.standard_normal((n_samples, d)) * 10.0
    mask = rng.choice([0, 1], size=(n_samples, d), p=[0.95, 0.05])
    x = x * (1 - mask) + outliers * mask
    x = x / np.linalg.norm(x, axis=1, keepdims=True)

    print(f"Comparison on Heavy-Tailed Mixture Data (d={d}, b={bit_width})")
    print("-" * 65)

    # 1. Package Baseline (Rotation-based)
    tq_base = TQ_Base(d=d, bit_width=bit_width, seed=42)
    idx, nrm = tq_base.quantize(x)
    mse_base = np.mean((x - tq_base.dequantize(idx, nrm))**2)

    # 2. Experiment (Rotation-based)
    tq_rot = TQ_Exp_Rot(d=d, bit_width=bit_width, seed=42)
    idx, nrm = tq_rot.quantize(x)
    mse_rot = np.mean((x - tq_rot.dequantize(idx, nrm))**2)

    # 3. Typical 4-bit Uniform
    typ = Typical4BitQuant(bit_width=bit_width)
    idx, mn, mx = typ.quantize(x)
    mse_typ = np.mean((x - typ.dequantize(idx, mn, mx))**2)

    # 4. Experiment Iter 51 (No-Rotation, Data-Driven)
    tq_norot = TQ_Exp_NoRot(d=d, bit_width=bit_width, seed=42)
    ret = tq_norot.quantize(x)
    # Handle the extra return value for channel scales
    idx, nrm, bn, scales = ret
    mse_norot = np.mean((x - tq_norot.dequantize(idx, nrm, bn, scales))**2)

    print(f"{'Method':<30} | {'MSE':<12} | {'Ratio':<10}")
    print("-" * 65)
    print(f"{'TurboQuant Package (Rot)':<30} | {mse_base:.10f} | {mse_base/mse_base:.4f}")
    print(f"{'TurboQuant Exp (Rot)':<30} | {mse_rot:.10f} | {mse_rot/mse_base:.4f}")
    print(f"{'Typical 4-bit Uniform':<30} | {mse_typ:.10f} | {mse_typ/mse_base:.4f}")
    print(f"{'BiasedDequant Iter 51 (NoRot)':<30} | {mse_norot:.10f} | {mse_norot/mse_base:.4f}")
    print("-" * 65)

if __name__ == "__main__":
    run_comparison()
