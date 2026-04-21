"""BiasedDequant: Optimized quantization using Channel-Wise Scaling.

Applies channel-wise scaling (normalization) before quantization to better
handle outliers that are concentrated in specific channels.
"""

import numpy as np
from .codebook import optimal_centroids

class BiasedDequant:
    """A quantizer that uses bin means for dequantization with Channel-Wise Scaling."""

    def __init__(self, d: int, bit_width: int, seed: int = 42):
        self.d = d
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.rng = np.random.default_rng(seed)
        self.rotation = np.eye(d)

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Quantize and return (indices, norms, bin_means)."""
        single = x.ndim == 1
        if single:
            x = x[np.newaxis, :]

        # NEW IDEA: Channel-wise scaling (per-batch scaling factor for each dimension)
        # In real models, some channels have much larger values than others.
        # But for this experiment, we are per-vector.
        # Let's try per-vector channel-wise normalization.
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
            
            # Robust initialization
            row_thresholds = np.linspace(np.percentile(y_row, 0.5), np.percentile(y_row, 99.5), self.n_centroids + 1)[1:-1]
            
            curr_means = np.zeros(self.n_centroids)
            
            # Lloyd-Max (20 steps)
            for step in range(20):
                curr_indices = np.digitize(y_row, row_thresholds)
                curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                
                for i in range(self.n_centroids):
                    mask = (curr_indices == i)
                    if np.any(mask):
                        bin_data = y_row[mask]
                        # Use median/mean blend
                        alpha = 0.5 * (1.0 - step / 20.0)
                        curr_means[i] = (1 - alpha) * np.mean(bin_data) + alpha * np.median(bin_data)
                    else:
                        if i == 0: curr_means[i] = row_thresholds[0] - 1e-6
                        elif i == self.n_centroids - 1: curr_means[i] = row_thresholds[-1] + 1e-6
                        else: curr_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0
                curr_means.sort()
                row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                
                # Decay jitter
                if step < 10:
                    jitter_scale = (1.0 - step / 10.0) * (row_thresholds[-1] - row_thresholds[0]) * 0.01
                    row_thresholds += self.rng.normal(0, jitter_scale, size=row_thresholds.shape)
                    row_thresholds.sort()
            
            # Final assignment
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
