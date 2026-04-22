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
from experiment.layers.reshape import ReshapeLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline

# Load real model data utility from benchmark script
from benchmarks.benchmark_solid_all import get_kv_batch, FastRotateLayer

def analyze_top_candidates_fast():
    print("Collecting real model K-cache data (Fast Batch)...")
    X = get_kv_batch(batch_size=64) 
    n, d = X.shape
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
    
    bit_width = 4
    
    # Define Ultimate Candidates
    pipelines = {
        "TurboQuant (Base)": TwoStagePipeline(
            QuantizationPipeline([
                NormalizeLayer(), 
                RotateLayer(d=d, seed=42), 
                ReshapeLayer(target_shape=(-1,)),
                FixedGaussianLayer(d_original=d, bit_width=bit_width - 1),
                ReshapeLayer(target_shape=(n, d))
            ]),
            QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
        ),
        "BOQ (NoRot)": QuantizationPipeline([
            ChannelScaleLayer(), 
            NormalizeLayer(), 
            ReshapeLayer(target_shape=(-1,)),
            BOQLayer(bit_width=bit_width, seed=42),
            ReshapeLayer(target_shape=(n, d))
        ]),
        "FastRot -> BOQ": QuantizationPipeline([
            NormalizeLayer(), 
            FastRotateLayer(d=d, seed=42), 
            ReshapeLayer(target_shape=(-1,)),
            BOQLayer(bit_width=bit_width, seed=42),
            ReshapeLayer(target_shape=(n, d))
        ])
    }

    # Collect Residuals
    residuals = {}
    print("Calculating residuals for candidates...")
    for name, pipe in pipelines.items():
        res = pipe.run_full_cycle(X_norm)
        residuals[name] = (X_norm - res['reconstructed']).flatten()
    
    # --- Statistics ---
    print("\nError Statistics (4-bit, Fast Batch):")
    for name, err in residuals.items():
        print(f"{name}:")
        print(f"  MSE: {np.mean(err**2):.2e}")
        print(f"  Kurtosis: {kurtosis(err):.2f}")

    # --- Plots ---
    plt.figure(figsize=(14, 6))
    colors = {'TurboQuant (Base)': 'blue', 'BOQ (NoRot)': 'green', 'FastRot -> BOQ': 'red'}
    
    plt.subplot(1, 2, 1)
    for name, err in residuals.items():
        plt.hist(err, bins=100, density=True, alpha=0.3, label=name, color=colors.get(name, 'black'))
    plt.title("Fast Batch Error PDF Comparison (4-bit)")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)

    plt.subplot(1, 2, 2)
    for name, err in residuals.items():
        sorted_err = np.sort(np.abs(err))
        yvals = np.arange(len(sorted_err)) / float(len(sorted_err))
        plt.plot(sorted_err, yvals, label=name, color=colors.get(name, 'black'), lw=2)
    plt.title("Fast Batch Error CDF Comparison (4-bit)")
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig("analysis/global_candidate_profiles.png", dpi=300)
    print("Saved 'analysis/global_candidate_profiles.png'")

if __name__ == "__main__":
    analyze_top_candidates_fast()
