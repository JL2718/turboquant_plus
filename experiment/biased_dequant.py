"""BiasedDequant: Optimized quantization using K-Means++ Initialization.

Uses the K-Means++ initialization algorithm to select initial centroids that
are well-spread across the distribution, improving convergence.
"""

import numpy as np
from .codebook import optimal_centroids

class BiasedDequant:
    """A quantizer that uses bin means for dequantization with K-Means++ Initialization."""

    def __init__(self, d: int, bit_width: int, seed: int = 42):
        self.d = d
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.rng = np.random.default_rng(seed)
        self.rotation = np.eye(d)

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Quantize and return (indices, norms, bin_means, channel_scales)."""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        channel_scales = np.max(np.abs(x), axis=0) + 1e-6
        x_scaled = x / channel_scales
        
        norms = np.linalg.norm(x_scaled, axis=1)
        safe_norms = np.where(norms > 0, norms, 1.0)
        y = x_scaled / safe_norms[:, np.newaxis]

        batch_size = y.shape[0]
        indices = np.zeros_like(y, dtype=np.int32)
        bin_means = np.zeros((batch_size, self.n_centroids))

        for r in range(batch_size):
            y_row = y[r]
            
            # K-Means++ Initialization
            centroids = [self.rng.choice(y_row)]
            for _ in range(self.n_centroids - 1):
                dists = np.min([np.abs(y_row - c) for c in centroids], axis=0)
                probs = dists**2 / np.sum(dists**2)
                centroids.append(self.rng.choice(y_row, p=probs))
            
            curr_means = np.sort(np.array(centroids))
            row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
            
            # Lloyd-Max (20 steps)
            for step in range(20):
                curr_indices = np.digitize(y_row, row_thresholds)
                curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                
                for i in range(self.n_centroids):
                    mask = (curr_indices == i)
                    if np.any(mask):
                        bin_data = y_row[mask]
                        alpha = 0.5 * (1.0 - step / 20.0)
                        curr_means[i] = (1 - alpha) * np.mean(bin_data) + alpha * np.median(bin_data)
                    else:
                        if i == 0: curr_means[i] = row_thresholds[0] - 1e-6
                        elif i == self.n_centroids - 1: curr_means[i] = row_thresholds[-1] + 1e-6
                        else: curr_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0
                curr_means.sort()
                row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                
                if step < 10:
                    jitter_scale = (1.0 - step / 10.0) * (row_thresholds[-1] - row_thresholds[0]) * 0.01
                    row_thresholds += self.rng.normal(0, jitter_scale, size=row_thresholds.shape)
                    row_thresholds.sort()
            
            for i in range(self.n_centroids):
                mask = (curr_indices == i)
                if np.any(mask):
                    curr_means[i] = np.mean(y_row[mask])
            
            indices[r] = curr_indices
            bin_means[r] = curr_means

        return indices, norms, bin_means, channel_scales

    def dequantize(self, indices: np.ndarray, norms: np.ndarray, bin_means: np.ndarray, channel_scales: np.ndarray) -> np.ndarray:
        """Dequantize using the provided bin_means and channel_scales."""
        batch_size = indices.shape[0]
        rows = np.arange(batch_size)[:, np.newaxis]
        y_hat = bin_means[rows, indices]
        
        x_scaled_hat = y_hat * norms[:, np.newaxis]
        x_hat = x_scaled_hat * channel_scales
        return x_hat
