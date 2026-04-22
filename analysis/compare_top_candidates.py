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
from experiment.layers.kmeans import KMeansLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.reshape import ReshapeLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline
from experiment.core.centroids import arithmetic_mean, smsr_centroid

# Load real model data utility from benchmark script
from benchmarks.benchmark_solid_all import get_kv_batch_global, FastRotateLayer

def analyze_top_candidates_definitive():
    print("Collecting real model K-cache data (Global Batch)...")
    k_all = get_kv_batch_global() # (num_layers, num_heads, seq_len, head_dim)
    num_layers, num_heads, seq_len, head_dim = k_all.shape
    
    # Combined per head
    X_global = k_all.transpose(1, 0, 2, 3).reshape(num_heads, -1, head_dim)
    head_0 = X_global[0]
    head_0_norm = head_0 / (np.linalg.norm(head_0, axis=1, keepdims=True) + 1e-10)
    
    bit_width = 4
    d = head_dim
    
    # Define Definitive Top Candidates
    pipelines = {
        "TurboQuant-Orig": TwoStagePipeline(
            QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d_original=d, bit_width=bit_width-1)]),
            QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
        ),
        "KMeans-SMSR": QuantizationPipeline([
            ChannelScaleLayer(), NormalizeLayer(), KMeansLayer(bit_width=bit_width, centroid_func=smsr_centroid)
        ]),
        "Hybrid-SMSR": QuantizationPipeline([
            NormalizeLayer(), FastRotateLayer(d=d, seed=42), KMeansLayer(bit_width=bit_width, centroid_func=smsr_centroid)
        ])
    }

    # Collect Residuals
    residuals = {}
    print("Calculating residuals for definitive candidates...")
    for name, pipe in pipelines.items():
        res = pipe.run_full_cycle(head_0_norm)
        residuals[name] = (head_0_norm - res['reconstructed']).flatten()
    
    # --- Statistics ---
    print("\nError Statistics (4-bit, Global Batch):")
    for name, err in residuals.items():
        print(f"{name}:")
        print(f"  MSE: {np.mean(err**2):.2e}")
        print(f"  Kurtosis: {kurtosis(err):.2f}")

    # --- Plots ---
    plt.figure(figsize=(14, 6))
    colors = {'TurboQuant-Orig': 'blue', 'KMeans-SMSR': 'green', 'Hybrid-SMSR': 'red'}
    
    plt.subplot(1, 2, 1)
    for name, err in residuals.items():
        plt.hist(err, bins=100, density=True, alpha=0.3, label=name, color=colors.get(name, 'black'))
    plt.title("Definitive Error PDF Comparison (4-bit)")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)

    plt.subplot(1, 2, 2)
    for name, err in residuals.items():
        sorted_err = np.sort(np.abs(err))
        yvals = np.arange(len(sorted_err)) / float(len(sorted_err))
        plt.plot(sorted_err, yvals, label=name, color=colors.get(name, 'black'), lw=2)
    plt.title("Definitive Error CDF Comparison (4-bit)")
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig("analysis/definitive_profiles.png", dpi=300)
    print("Saved 'analysis/definitive_profiles.png'")

if __name__ == "__main__":
    analyze_top_candidates_definitive()
