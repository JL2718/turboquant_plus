import numpy as np
import sys
import os
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, skew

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

# Load real model data utility from benchmark script
from benchmarks.benchmark_solid_all import get_real_k_cache, FastRotateLayer

def analyze_top_candidates():
    print("Collecting real model K-cache data...")
    k_real = get_real_k_cache() 
    num_heads, seq_len, head_dim = k_real.shape
    x_real = k_real.reshape(-1, head_dim).astype(np.float32)
    x_real /= (np.linalg.norm(x_real, axis=1, keepdims=True) + 1e-10)
    
    bit_width = 4
    d = head_dim
    
    # Define Top Candidates
    pipelines = {
        "TurboQuant (Base)": TwoStagePipeline(
            QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width-1)]),
            QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
        ),
        "BOQ-Lite (NoRot)": QuantizationPipeline([
            NormalizeLayer(), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
        ]),
        "FastRot-BOQ (Hybrid)": QuantizationPipeline([
            NormalizeLayer(), FastRotateLayer(d=d, seed=42), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
        ])
    }

    # Collect Residuals
    residuals = {}
    print("Calculating residuals for top candidates...")
    for name, pipe in pipelines.items():
        comp = pipe.quantize(x_real)
        recon = pipe.dequantize(comp)
        residuals[name] = (x_real - recon).flatten()
    
    # --- Statistics ---
    print("\nError Statistics (4-bit):")
    for name, err in residuals.items():
        print(f"{name}:")
        print(f"  MSE: {np.mean(err**2):.2e}")
        print(f"  Kurtosis: {kurtosis(err):.2f}")
        print(f"  Sparsity (<1e-4): {np.sum(np.abs(err) < 1e-4) / len(err) * 100:.1f}%")

    # --- Plots ---
    plt.figure(figsize=(14, 6))
    
    colors = {'TurboQuant (Base)': 'blue', 'BOQ-Lite (NoRot)': 'green', 'FastRot-BOQ (Hybrid)': 'red'}
    
    # 1. PDF Comparison
    plt.subplot(1, 2, 1)
    for name, err in residuals.items():
        plt.hist(err, bins=100, density=True, alpha=0.3, label=name, color=colors[name])
    plt.title("Error PDF Comparison (4-bit)")
    plt.xlabel("Quantization Error")
    plt.ylabel("Density (Log Scale)")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)

    # 2. CDF Comparison
    plt.subplot(1, 2, 2)
    for name, err in residuals.items():
        sorted_err = np.sort(np.abs(err))
        yvals = np.arange(len(sorted_err)) / float(len(sorted_err))
        plt.plot(sorted_err, yvals, label=name, color=colors[name], lw=2)
    
    plt.title("Error CDF Comparison (4-bit)")
    plt.xlabel("Absolute Quantization Error")
    plt.ylabel("Cumulative Probability")
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig("analysis/top_candidate_profiles.png", dpi=300)
    print("Saved 'analysis/top_candidate_profiles.png'")

if __name__ == "__main__":
    analyze_top_candidates()
