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
from experiment.layers.uniform import UniformQuantizerLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.reshape import ReshapeLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline
from experiment.core.centroids import smsr_centroid

# Load real model data utility from benchmark script
from benchmarks.benchmark_solid_all import get_kv_batch_global, FastRotateLayer

def analyze_all_candidates_definitive():
    print("Collecting real model K-cache data (n=256)...")
    X = get_kv_batch_global(batch_size=256) 
    n, d = X.shape
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    
    bit_width = 4
    
    # Define Candidate Set
    pipelines = {
        "TurboQuant-Orig": TwoStagePipeline(
            QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d_original=d, bit_width=bit_width-1)]),
            QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
        ),
        "BOQ-SMSR": QuantizationPipeline([
            ChannelScaleLayer(), NormalizeLayer(), KMeansLayer(bit_width=bit_width, centroid_func=smsr_centroid)
        ]),
        "Hybrid-SMSR": QuantizationPipeline([
            NormalizeLayer(), FastRotateLayer(d=d, seed=42), KMeansLayer(bit_width=bit_width, centroid_func=smsr_centroid)
        ]),
        "Uniform-Mean": QuantizationPipeline([
            NormalizeLayer(), UniformQuantizerLayer(bit_width=bit_width, use_bin_mean=True)
        ]),
        "Uniform-Mid": QuantizationPipeline([
            NormalizeLayer(), UniformQuantizerLayer(bit_width=bit_width, use_bin_mean=False)
        ])
    }

    # Collect Residuals
    residuals = {}
    print("Calculating residuals for all candidates...")
    for name, pipe in pipelines.items():
        res = pipe.run_full_cycle(X_norm)
        residuals[name] = (X_norm - res['reconstructed']).flatten()
    
    # --- Plots ---
    plt.figure(figsize=(16, 7))
    
    # Use distinct colors
    colors = {
        'TurboQuant-Orig': 'blue', 
        'BOQ-SMSR': 'green', 
        'Hybrid-SMSR': 'red',
        'Uniform-Mean': 'orange',
        'Uniform-Mid': 'gray'
    }
    
    # 1. PDF Comparison
    plt.subplot(1, 2, 1)
    for name, err in residuals.items():
        plt.hist(err, bins=100, density=True, alpha=0.25, label=name, color=colors[name])
    plt.title("Error PDF Comparison (4-bit, n=256)")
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
    
    plt.title("Error CDF Comparison (4-bit, n=256)")
    plt.xlabel("Absolute Quantization Error")
    plt.ylabel("Cumulative Probability")
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig("analysis/definitive_profiles_final.png", dpi=300)
    print("Saved 'analysis/definitive_profiles_final.png'")

if __name__ == "__main__":
    analyze_all_candidates_definitive()
