"""BiasedDequant: Hypothesis test for biasing dequant values with bin means.

Goal: Test if using the actual mean value in each bin for dequantization
improves accuracy over standard TurboQuant.
"""

import numpy as np
from .rotation import random_rotation_dense

class BiasedDequant:
    """A quantizer that tracks the actual mean of values in each bin during quantization."""

    def __init__(self, d: int, bit_width: int, seed: int = 42):
        self.d = d
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        
        # Eliminate random rotation
        # self.rotation = random_rotation_dense(d, rng)
        self.rotation = np.eye(d)

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantize and return (indices, norms, bin_means)."""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        norms = np.linalg.norm(x, axis=1)
        safe_norms = np.where(norms > 0, norms, 1.0)
        x_normalized = x / safe_norms[:, np.newaxis]

        # No rotation applied here
        y = x_normalized

        # Initialize indices and bin_means
        batch_size = y.shape[0]
        indices = np.zeros_like(y, dtype=np.int32)
        bin_means = np.zeros((batch_size, self.n_centroids))
        
        # Initial thresholds shared for starting point
        # After removing rotation, values might be larger/smaller
        sigma = 1.0 / np.sqrt(self.d)
        base_thresholds = np.linspace(-3 * sigma, 3 * sigma, self.n_centroids - 1)

        for r in range(batch_size):
            y_row = y[r]
            best_mse = float('inf')
            best_bin_means = None
            best_indices = None
            
            # Initial thresholds might need better initialization now
            # 1. Trimmed linear (1-99)
            # 2. Trimmed linear (5-95)
            # 3. Equi-probable
            # 4. Gaussian-optimal (standard N(0, 1/d) assumption)
            sigma = 1.0 / np.sqrt(self.d)
            gauss_thresholds = np.linspace(-3 * sigma, 3 * sigma, self.n_centroids + 1)[1:-1]
            
            inits = [
                np.linspace(np.percentile(y_row, 1), np.percentile(y_row, 99), self.n_centroids + 1)[1:-1],  # Trimmed 1-99
                np.linspace(np.percentile(y_row, 5), np.percentile(y_row, 95), self.n_centroids + 1)[1:-1],  # Trimmed 5-95
                np.percentile(y_row, np.linspace(0, 100, self.n_centroids + 1)[1:-1]),  # Equi-probable
                gauss_thresholds # Fixed Gaussian assumption
            ]
            
            for start_thresholds in inits:
                row_thresholds = start_thresholds.copy()
                curr_indices = np.zeros_like(y_row, dtype=np.int32)
                curr_means = np.zeros(self.n_centroids)
                
                for _ in range(100):  # More iterations for refinement
                    curr_indices = np.digitize(y_row, row_thresholds)
                    curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                    
                    for i in range(self.n_centroids):
                        mask = (curr_indices == i)
                        if np.any(mask):
                            curr_means[i] = np.mean(y_row[mask])
                        else:
                            # Handle empty bins better
                            if i == 0:
                                curr_means[i] = row_thresholds[0] - 1e-6
                            elif i == self.n_centroids - 1:
                                curr_means[i] = row_thresholds[-1] + 1e-6
                            else:
                                curr_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0
                    
                    row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                
                # Calculate MSE for this initialization
                y_hat = curr_means[curr_indices]
                mse = np.mean((y_row - y_hat) ** 2)
                
                if mse < best_mse:
                    best_mse = mse
                    best_bin_means = curr_means.copy()
                    best_indices = curr_indices.copy()
            
            indices[r] = best_indices
            bin_means[r] = best_bin_means

        if single:
            return indices[0], norms[0], bin_means[0]
        return indices, norms, bin_means

    def dequantize(self, indices: np.ndarray, norms: np.ndarray, bin_means: np.ndarray) -> np.ndarray:
        """Dequantize using the provided bin_means."""
        single = indices.ndim == 1
        if single:
            indices = indices[np.newaxis, :]
            norms = np.array([norms])
            bin_means = bin_means[np.newaxis, :]

        # Reconstruction using bin_means (per-row indexing)
        batch_size = indices.shape[0]
        rows = np.arange(batch_size)[:, np.newaxis]
        y_hat = bin_means[rows, indices]
        
        # No inverse rotation
        x_hat = y_hat
        
        # Rescale
        x_hat = x_hat * norms[:, np.newaxis]
        
        if single:
            return x_hat[0]
        return x_hat
