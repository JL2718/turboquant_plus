import numpy as np
import experiment as tq_exp
from experiment.biased_dequant import BiasedDequant

def run_test():
    d = 128
    bit_width = 3
    rng = np.random.default_rng(42)
    
    # Generate test data (mixture of normals or standard normal)
    # real KV cache can be non-Gaussian, but let's start simple
    x = rng.standard_normal((100, d))
    # Normalize each row
    x = x / np.linalg.norm(x, axis=1, keepdims=True)

    # Use BiasedDequant
    bd = BiasedDequant(d=d, bit_width=bit_width, seed=42)
    indices, norms, bin_means = bd.quantize(x)
    x_hat = bd.dequantize(indices, norms, bin_means)
    
    mse = np.mean((x - x_hat) ** 2)
    
    # Output the MSE as a single number for the verify command
    print(f"{mse:.12f}")

if __name__ == "__main__":
    run_test()
