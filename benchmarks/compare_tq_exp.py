"""Compare TurboQuant (installed package) vs Experiment (local module)."""

import numpy as np
import turboquant as tq_pkg
import experiment as tq_exp

def compare():
    d = 128
    bit_width = 3
    rng = np.random.default_rng(42)
    x = rng.standard_normal(d)
    x = x / np.linalg.norm(x)

    print(f"Comparing {bit_width}-bit TurboQuant (d={d})")
    
    # Package version
    tq_p = tq_pkg.TurboQuant(d=d, bit_width=bit_width, seed=42)
    x_hat_p = tq_p.dequantize(tq_p.quantize(x))
    mse_p = np.mean((x - x_hat_p) ** 2)
    
    # Experiment version
    tq_e = tq_exp.TurboQuant(d=d, bit_width=bit_width, seed=42)
    x_hat_e = tq_e.dequantize(tq_e.quantize(x))
    mse_e = np.mean((x - x_hat_e) ** 2)

    print(f"Package MSE:    {mse_p:.8f}")
    print(f"Experiment MSE: {mse_e:.8f}")
    
    if np.allclose(x_hat_p, x_hat_e):
        print("✅ Results are identical (as expected before any modifications).")
    else:
        print("❌ Results differ.")

if __name__ == "__main__":
    compare()
