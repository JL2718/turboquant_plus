import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.getcwd())

from experiment.layers.normalize import NormalizeLayer
from experiment.layers.boq import BOQLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.reshape import ReshapeLayer
from experiment.pipelines.pipeline import QuantizationPipeline

def _calculate_smsr_centroid(data: np.ndarray) -> float:
    if len(data) == 0: return 0.0
    sign = np.sign(np.mean(data))
    return sign * (np.mean(np.sqrt(np.abs(data) + 1e-12)))**2

def standalone_boq_norot(x, bit_width):
    # 1. Channel Scale
    scales = np.max(np.abs(x), axis=0) + 1e-6
    x_scaled = x / scales
    
    # 2. Normalize
    norms = np.linalg.norm(x_scaled, axis=1, keepdims=True)
    y = x_scaled / (norms + 1e-10)
    
    # 3. Quantize (Flat)
    y_flat = y.flatten()
    n_centroids = 1 << bit_width
    # Simplified Lloyd-Max (1 step for debug)
    centroids = np.linspace(np.min(y_flat), np.max(y_flat), n_centroids)
    indices = np.digitize(y_flat, (centroids[:-1] + centroids[1:])/2.0)
    indices = np.clip(indices, 0, n_centroids - 1)
    # Get SMSR centroids for these indices
    new_centroids = np.zeros(n_centroids)
    for i in range(n_centroids):
        mask = (indices == i)
        if np.any(mask):
            new_centroids[i] = _calculate_smsr_centroid(y_flat[mask])
    
    # 4. Dequantize
    y_hat_flat = new_centroids[indices]
    y_hat = y_hat_flat.reshape(y.shape)
    
    # 5. Inverse Normalize
    x_scaled_hat = y_hat * norms
    
    # 6. Inverse Scale
    x_hat = x_scaled_hat * scales
    return x_hat, np.mean((x - x_hat)**2)

def debug_solid_pipeline():
    d, n, b = 64, 64, 4
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n, d))
    
    print(f"DEBUG: Comparing Standalone vs SOLID Pipeline (b={b})")
    
    # 1. Standalone
    x_hat_s, mse_s = standalone_boq_norot(x, b)
    print(f"Standalone MSE: {mse_s:.10f}")
    
    # 2. SOLID Pipeline
    # To match standalone simplified Lloyd-Max, I'll need a controlled layer
    # but let's just check if BOQLayer at least produces something reasonable
    pipeline = QuantizationPipeline([
        ChannelScaleLayer(),
        NormalizeLayer(),
        ReshapeLayer(target_shape=(-1,)),
        BOQLayer(bit_width=b, n_inits=1, n_refine=2, seed=42),
        ReshapeLayer(target_shape=(n, d))
    ])
    
    results = pipeline.run_full_cycle(x)
    print(f"SOLID Pipeline MSE: {results['mse']:.10f}")
    
    # Check if results are in the same ballpark
    if results['mse'] > 1.0:
        print("❌ SOLID Pipeline MSE is extremely high! Investigation required.")
    else:
        print("✅ SOLID Pipeline MSE is reasonable.")

    # TRACE INSPECTION
    print("\nTracing forward pass magnitudes:")
    for i, step in enumerate(pipeline.trace):
        mag = np.mean(np.abs(step.data))
        print(f"  Step {i} ({type(step).__name__}): Mean Abs = {mag:.6f}")

if __name__ == "__main__":
    debug_solid_pipeline()
