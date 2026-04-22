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
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.qjl import QJLLayer
from experiment.pipelines.pipeline import QuantizationPipeline, TwoStagePipeline

# Load real model data utility from benchmark script
from benchmarks.benchmark_solid_all import get_real_k_cache

def analyze_error_distribution():
    print("Collecting real model K-cache data...")
    k_real = get_real_k_cache() 
    num_heads, seq_len, head_dim = k_real.shape
    x_real = k_real.reshape(-1, head_dim).astype(np.float32)
    x_real /= (np.linalg.norm(x_real, axis=1, keepdims=True) + 1e-10)
    
    bit_width = 4
    d = head_dim
    
    # 1. Pipeline: TurboQuant (Baseline)
    tq_s1 = QuantizationPipeline([NormalizeLayer(), RotateLayer(d=d, seed=42), FixedGaussianLayer(d=d, bit_width=bit_width-1)])
    tq_s2 = QuantizationPipeline([QJLLayer(d=d, seed=42+1000)])
    tq_pipe = TwoStagePipeline(tq_s1, tq_s2)

    # 2. Pipeline: Iteration 51 (NoRot)
    iter51_pipe = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), LloydMaxLayer(bit_width=bit_width, n_inits=5, n_refine=20, seed=42)])

    # Collect Residuals
    print("Calculating residuals...")
    
    # TurboQuant Residual
    comp_tq = tq_pipe.quantize(x_real)
    recon_tq = tq_pipe.dequantize(comp_tq)
    err_tq = (x_real - recon_tq).flatten()
    
    # Iter 51 Residual
    comp_51 = iter51_pipe.quantize(x_real)
    recon_51 = iter51_pipe.dequantize(comp_51)
    err_51 = (x_real - recon_51).flatten()
    
    # --- Statistics ---
    print("\nError Statistics:")
    for name, err in [("TurboQuant", err_tq), ("Iteration 51", err_51)]:
        print(f"{name}:")
        print(f"  Variance: {np.var(err):.2e}")
        print(f"  Skewness: {skew(err):.4f}")
        print(f"  Kurtosis: {kurtosis(err):.2f} (Gaussian=0.0)")
        print(f"  Max Abs Err: {np.max(np.abs(err)):.6f}")

    # --- Plots ---
    print("\nGenerating plots in 'analysis/' folder...")
    
    plt.figure(figsize=(12, 5))
    
    # 1. PDF Comparison (Histogram)
    plt.subplot(1, 2, 1)
    plt.hist(err_tq, bins=100, density=True, alpha=0.5, label='TurboQuant (Rotated)', color='blue')
    plt.hist(err_51, bins=100, density=True, alpha=0.5, label='Iteration 51 (NoRot)', color='green')
    plt.title("Error Probability Density Function (PDF)")
    plt.xlabel("Quantization Error (Residual)")
    plt.ylabel("Density")
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 2. CDF Comparison
    plt.subplot(1, 2, 2)
    sorted_tq = np.sort(np.abs(err_tq))
    sorted_51 = np.sort(np.abs(err_51))
    yvals = np.arange(len(sorted_tq)) / float(len(sorted_tq))
    
    plt.plot(sorted_tq, yvals, label='TurboQuant (Rotated)', color='blue')
    plt.plot(sorted_51, yvals, label='Iteration 51 (NoRot)', color='green')
    plt.title("Error Cumulative Distribution Function (CDF)")
    plt.xlabel("Absolute Quantization Error")
    plt.ylabel("Cumulative Probability")
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("analysis/error_profiles.png", dpi=300)
    print("Saved 'analysis/error_profiles.png'")

    # --- Sparsity Analysis ---
    # Show that NoRot errors are more concentrated around zero
    thresh = 1e-4
    sparsity_tq = np.sum(np.abs(err_tq) < thresh) / len(err_tq)
    sparsity_51 = np.sum(np.abs(err_51) < thresh) / len(err_51)
    print(f"\nSparsity Analysis (Errors < {thresh}):")
    print(f"  TurboQuant:   {sparsity_tq*100:.1f}%")
    print(f"  Iteration 51: {sparsity_51*100:.1f}%")

if __name__ == "__main__":
    analyze_error_distribution()
