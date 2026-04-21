import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.getcwd())

from turboquant.turboquant import TurboQuantMSE
from experiment.biased_dequant import BiasedDequant

class Typical4BitQuant:
    """Typical 4-bit uniform quantizer (min-max scaling per vector)."""
    def __init__(self, bit_width=4):
        self.bit_width = bit_width
        self.n_levels = 1 << bit_width

    def quantize(self, x):
        # Per-vector min/max
        min_vals = x.min(axis=1, keepdims=True)
        max_vals = x.max(axis=1, keepdims=True)
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1.0
        
        # Scale to [0, n_levels-1]
        x_scaled = (x - min_vals) / range_vals * (self.n_levels - 1)
        indices = np.round(x_scaled).astype(np.int32)
        indices = np.clip(indices, 0, self.n_levels - 1)
        return indices, min_vals, max_vals

    def dequantize(self, indices, min_vals, max_vals):
        range_vals = max_vals - min_vals
        x_hat = indices.astype(np.float32) / (self.n_levels - 1) * range_vals + min_vals
        return x_hat

def run_verify():
    d = 1536
    bit_width = 4  # Use 4-bit as typical standard
    rng = np.random.default_rng(42)
    
    # Generate test data (mixture of normals to simulate outliers/skew)
    # Mixture of 90% N(0, 1) and 10% N(0, 5) to have some outliers
    n_samples = 200
    x = rng.standard_normal((n_samples, d))
    outliers = rng.standard_normal((n_samples, d)) * 5.0
    mask = rng.choice([0, 1], size=(n_samples, d), p=[0.9, 0.1])
    x = x * (1 - mask) + outliers * mask
    
    # Normalize each row (like real KV cache quantization often does)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)

    # 1. Baseline: TurboQuant (with rotation)
    tq = TurboQuantMSE(d=d, bit_width=bit_width, seed=42)
    indices_tq, norms_tq = tq.quantize(x)
    x_hat_tq = tq.dequantize(indices_tq, norms_tq)
    mse_tq = np.mean((x - x_hat_tq) ** 2)

    # 2. Typical 4-bit: Uniform min-max
    typ = Typical4BitQuant(bit_width=bit_width)
    indices_typ, min_typ, max_typ = typ.quantize(x)
    x_hat_typ = typ.dequantize(indices_typ, min_typ, max_typ)
    mse_typ = np.mean((x - x_hat_typ) ** 2)

    # 3. Experiment: BiasedDequant (current implementation)
    bd = BiasedDequant(d=d, bit_width=bit_width, seed=42)
    # Update for channel-wise scaling return values
    ret = bd.quantize(x)
    if len(ret) == 4:
        indices_bd, norms_bd, bin_means, channel_scales = ret
        x_hat_bd = bd.dequantize(indices_bd, norms_bd, bin_means, channel_scales)
    else:
        indices_bd, norms_bd, bin_means = ret
        x_hat_bd = bd.dequantize(indices_bd, norms_bd, bin_means)
        
    mse_bd = np.mean((x - x_hat_bd) ** 2)
    
    # Metric: Normalized MSE (relative to TurboQuant)
    metric = mse_bd / mse_tq
    print(f"{metric:.12f}")

if __name__ == "__main__":
    run_verify()
