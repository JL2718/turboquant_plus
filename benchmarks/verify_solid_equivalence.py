import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.getcwd())

from turboquant.turboquant import TurboQuantMSE as TQ_Original
from experiment.layers.normalize import NormalizeLayer
from experiment.layers.rotate import RotateLayer
from experiment.layers.fixed_gaussian import FixedGaussianLayer
from experiment.pipelines.pipeline import QuantizationPipeline

def verify_baseline_equivalence():
    d = 128
    bit_width = 4
    n_samples = 100
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n_samples, d))
    
    print("Verifying SOLID Baseline Equivalence...")

    # 1. Original TurboQuant (from turboquant/ module)
    # Note: original code uses norm_correction=True by default. 
    # My SOLID NormalizeLayer backward is exact, which matches nc=True.
    tq_orig = TQ_Original(d=d, bit_width=bit_width, seed=42)
    idx_orig, nrm_orig = tq_orig.quantize(x)
    x_hat_orig = tq_orig.dequantize(idx_orig, nrm_orig)
    
    # 2. SOLID Pipeline with FixedGaussianLayer
    baseline_pipeline = QuantizationPipeline([
        NormalizeLayer(),
        RotateLayer(d=d, seed=42),
        FixedGaussianLayer(d=d, bit_width=bit_width)
    ])
    
    results = baseline_pipeline.run_full_cycle(x)
    x_hat_new = results['reconstructed']
    
    mse_diff = np.mean((x_hat_orig - x_hat_new)**2)
    print(f"    MSE Difference: {mse_diff:.2e}")
    
    if np.allclose(x_hat_orig, x_hat_new, atol=1e-10):
        print("    ✅ SOLID Baseline Matches Original TurboQuant Exactly!")
    else:
        print("    ❌ SOLID Baseline Mismatch.")
        print(f"    Original MSE: {np.mean((x - x_hat_orig)**2):.10f}")
        print(f"    New Pipe MSE: {results['mse']:.10f}")

if __name__ == "__main__":
    verify_baseline_equivalence()
