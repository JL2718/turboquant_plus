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
        
        rng = np.random.default_rng(seed)
        self.rotation = random_rotation_dense(d, rng)
        
        # Scale for N(0, 1/d) distribution
        sigma = 1.0 / np.sqrt(d)
        self.thresholds = np.linspace(-3 * sigma, 3 * sigma, self.n_centroids - 1)

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantize and return (indices, norms, bin_means)."""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        norms = np.linalg.norm(x, axis=1)
        safe_norms = np.where(norms > 0, norms, 1.0)
        x_normalized = x / safe_norms[:, np.newaxis]

        # Rotate normalized vectors
        y = (self.rotation @ x_normalized.T).T

        # Initialize indices and bin_means
        batch_size = y.shape[0]
        indices = np.zeros_like(y, dtype=np.int32)
        bin_means = np.zeros((batch_size, self.n_centroids))
        
        # Initial thresholds shared for starting point
        sigma = 1.0 / np.sqrt(self.d)
        base_thresholds = np.linspace(-3 * sigma, 3 * sigma, self.n_centroids - 1)

        for r in range(batch_size):
            y_row = y[r]
            # Start with base thresholds
            row_thresholds = base_thresholds.copy()
            
            # Lloyd-Max iterations (5 for better convergence)
            for _ in range(5):
                idx_row = np.digitize(y_row, row_thresholds)
                idx_row = np.clip(idx_row, 0, self.n_centroids - 1)
                
                # Update centroids (bin means)
                current_means = np.zeros(self.n_centroids)
                for i in range(self.n_centroids):
                    mask = (idx_row == i)
                    if np.any(mask):
                        current_means[i] = np.mean(y_row[mask])
                    else:
                        # Fallback for empty bins: use old thresholds
                        if i == 0:
                            current_means[i] = row_thresholds[0] - 0.1
                        elif i == self.n_centroids - 1:
                            current_means[i] = row_thresholds[-1] + 0.1
                        else:
                            current_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0
                
                # Update thresholds to be halfway between centroids
                row_thresholds = (current_means[:-1] + current_means[1:]) / 2.0
            
            # Final assignment
            idx_row = np.digitize(y_row, row_thresholds)
            idx_row = np.clip(idx_row, 0, self.n_centroids - 1)
            indices[r] = idx_row
            
            # Final centroids for this row
            for i in range(self.n_centroids):
                mask = (idx_row == i)
                if np.any(mask):
                    bin_means[r, i] = np.mean(y_row[mask])
                else:
                    if i == 0:
                        bin_means[r, i] = row_thresholds[0] - 0.1
                    elif i == self.n_centroids - 1:
                        bin_means[r, i] = row_thresholds[-1] + 0.1
                    else:
                        bin_means[r, i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0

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
        
        # Norm correction: rescale each row back to unit norm
        # This can sometimes reduce MSE for biased quantizers.
        y_hat_norms = np.linalg.norm(y_hat, axis=1)
        safe_y_hat_norms = np.where(y_hat_norms > 0, y_hat_norms, 1.0)
        y_hat = y_hat / safe_y_hat_norms[:, np.newaxis]
        
        # Inverse rotation
        x_hat = (self.rotation.T @ y_hat.T).T
        
        # Rescale
        x_hat = x_hat * norms[:, np.newaxis]
        
        if single:
            return x_hat[0]
        return x_hat
