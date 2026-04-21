"""BiasedDequant: Optimized quantization using Truncated Lloyd-Max.

A simplified, fast implementation that uses the mean of each bin for dequantization
and implements 'Truncated Lloyd-Max' to handle outliers gracefully.
"""

import numpy as np
from .codebook import optimal_centroids

class BiasedDequant:
    """A quantizer that uses bin means for dequantization with minimal iterations."""

    def __init__(self, d: int, bit_width: int, seed: int = 42):
        self.d = d
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.rng = np.random.default_rng(seed)
        self.rotation = np.eye(d)  # No rotation

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantize and return (indices, norms, bin_means)."""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        norms = np.linalg.norm(x, axis=1)
        safe_norms = np.where(norms > 0, norms, 1.0)
        x_normalized = x / safe_norms[:, np.newaxis]
        y = x_normalized

        batch_size = y.shape[0]
        indices = np.zeros_like(y, dtype=np.int32)
        bin_means = np.zeros((batch_size, self.n_centroids))

        for r in range(batch_size):
            y_row = y[r]
            
            # Simple, effective initializations (only 3)
            # 1. 0.5-99.5 Percentile linear
            # 2. Equi-probable
            # 3. Gaussian-optimal (midpoints)
            sigma = 1.0 / np.sqrt(self.d)
            gauss_centroids = optimal_centroids(self.bit_width, self.d)
            gauss_thresholds = (gauss_centroids[:-1] + gauss_centroids[1:]) / 2.0
            
            inits = [
                np.linspace(np.percentile(y_row, 0.5), np.percentile(y_row, 99.5), self.n_centroids + 1)[1:-1],
                np.percentile(y_row, np.linspace(0, 100, self.n_centroids + 1)[1:-1]),
                gauss_thresholds
            ]

            best_init_mse = float('inf')
            best_init_thresholds = None
            
            # FAST Phase 1 (only 10 steps)
            for start_thresholds in inits:
                row_thresholds = start_thresholds.copy()
                curr_means = np.zeros(self.n_centroids)
                for _ in range(10):
                    curr_indices = np.digitize(y_row, row_thresholds)
                    curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                    for i in range(self.n_centroids):
                        mask = (curr_indices == i)
                        if np.any(mask):
                            curr_means[i] = np.mean(y_row[mask])
                        else:
                            curr_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0 if 0 < i < self.n_centroids-1 else row_thresholds[0]-1e-6
                    curr_means.sort()
                    row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                
                y_hat = curr_means[curr_indices]
                mse = np.mean((y_row - y_hat) ** 2)
                if mse < best_init_mse:
                    best_init_mse = mse
                    best_init_thresholds = start_thresholds.copy()

            # Phase 2: Refine the best initialization (only 20 steps)
            row_thresholds = best_init_thresholds.copy()
            curr_means = np.zeros(self.n_centroids)
            for _ in range(20):
                curr_indices = np.digitize(y_row, row_thresholds)
                curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                for i in range(self.n_centroids):
                    mask = (curr_indices == i)
                    if np.any(mask):
                        curr_means[i] = np.mean(y_row[mask])
                    else:
                        if i == 0: curr_means[i] = row_thresholds[0] - 1e-6
                        elif i == self.n_centroids - 1: curr_means[i] = row_thresholds[-1] + 1e-6
                        else: curr_means[i] = (row_thresholds[i - 1] + row_thresholds[i]) / 2.0
                curr_means.sort()
                row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0

            # Final assignment
            curr_indices = np.digitize(y_row, row_thresholds)
            curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
            
            indices[r] = curr_indices
            bin_means[r] = curr_means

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

        batch_size = indices.shape[0]
        rows = np.arange(batch_size)[:, np.newaxis]
        y_hat = bin_means[rows, indices]
        
        x_hat = y_hat * norms[:, np.newaxis]
        
        if single:
            return x_hat[0]
        return x_hat
