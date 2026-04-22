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
from experiment.layers.boq import BOQLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline

# Load real model data utility from benchmark script
from benchmarks.benchmark_solid_all import get_all_k_cache, FastRotateLayer

def analyze_top_candidates_global():
    print("Collecting real model K-cache data (Global Batch)...")
    k_all = get_all_k_cache() # (num_layers, num_heads, seq_len, head_dim)
    num_layers, num_heads, seq_len, head_dim = k_all.shape
    
    # Combined per head
    X_global = k_all.transpose(1, 0, 2, 3).reshape(num_heads, -1, head_dim)
    head_0 = X_global[0]
    head_0_norm = head_0 / (np.linalg.norm(head_0, axis=1, keepdims=True) + 1e-10)
    
    bit_width = 4
    d = head_dim
    
    # Define Top Candidates
    pipelines = {
        "TurboQuant (Base)": TwoStagePipeline(
            QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width-1)]),
            QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
        ),
        "FastRot-Mean (Head-Global)": QuantizationPipeline([
            NormalizeLayer(), FastRotateLayer(d=d, seed=42), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
        ]),
        "BOQ-Full (Head-Global)": QuantizationPipeline([
            ChannelScaleLayer(), NormalizeLayer(), BOQLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)
        ])
    }

    # Collect Residuals
    residuals = {}
    print("Calculating residuals for global top candidates...")
    for name, pipe in pipelines.items():
        comp = pipe.quantize(head_0_norm)
        recon = pipe.dequantize(comp)
        residuals[name] = (head_0_norm - recon).flatten()
    
    # --- Statistics ---
    print("\nError Statistics (4-bit, Global Batch):")
    for name, err in residuals.items():
        print(f"{name}:")
        print(f"  MSE: {np.mean(err**2):.2e}")
        print(f"  Kurtosis: {kurtosis(err):.2f}")

    # --- Plots ---
    plt.figure(figsize=(14, 6))
    colors = {'TurboQuant (Base)': 'blue', 'FastRot-Mean (Head-Global)': 'red', 'BOQ-Full (Head-Global)': 'green'}
    
    plt.subplot(1, 2, 1)
    for name, err in residuals.items():
        plt.hist(err, bins=100, density=True, alpha=0.3, label=name, color=colors.get(name, 'black'))
    plt.title("Global Batch Error PDF Comparison (4-bit)")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)

    plt.subplot(1, 2, 2)
    for name, err in residuals.items():
        sorted_err = np.sort(np.abs(err))
        yvals = np.arange(len(sorted_err)) / float(len(sorted_err))
        plt.plot(sorted_err, yvals, label=name, color=colors.get(name, 'black'), lw=2)
    plt.title("Global Batch Error CDF Comparison (4-bit)")
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig("analysis/global_candidate_profiles.png", dpi=300)
    print("Saved 'analysis/global_candidate_profiles.png'")

if __name__ == "__main__":
    analyze_top_candidates_global()
