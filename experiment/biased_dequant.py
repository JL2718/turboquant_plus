"""BiasedDequant: Optimized quantization using Multi-Symmetric K-Means++.

Runs 5 independent Symmetric K-Means++ initializations and selects the best
one after fast evaluation for deep refinement.
"""

import numpy as np
from .codebook import optimal_centroids

class BiasedDequant:
    """A quantizer that uses bin means for dequantization with Multi-Symmetric K-Means++."""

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
            
            best_init_mse = float('inf')
            best_init_means = None
            
            # NEW IDEA: 5 independent Symmetric K-Means++ attempts
            for _ in range(5):
                half = self.n_centroids // 2
                pos_data = y_row[y_row > 0]
                if len(pos_data) < half: pos_data = np.abs(y_row)
                
                centroids = [self.rng.choice(pos_data)]
                for _ in range(half - 1):
                    dists = np.min([np.abs(pos_data - c) for c in centroids], axis=0)
                    probs = dists**2
                    probs_sum = np.sum(probs)
                    if probs_sum > 1e-10:
                        probs = probs / probs_sum
                    else:
                        probs = np.ones_like(probs) / len(probs)
                    centroids.append(self.rng.choice(pos_data, p=probs))
                
                c_pos = np.array(centroids)
                curr_means = np.sort(np.concatenate([-c_pos, c_pos]))
                
                # Fast eval (5 steps)
                for _ in range(5):
                    row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                    curr_indices = np.digitize(y_row, row_thresholds)
                    curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                    for i in range(self.n_centroids):
                        mask = (curr_indices == i)
                        if np.any(mask): curr_means[i] = np.mean(y_row[mask])
                    curr_means.sort()
                
                mse = np.mean((y_row - curr_means[curr_indices])**2)
                if mse < best_init_mse:
                    best_init_mse = mse
                    best_init_means = curr_means.copy()

            curr_means = best_init_means
            # Deep Refinement (20 steps)
            for step in range(20):
                row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                curr_indices = np.digitize(y_row, row_thresholds)
                curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                for i in range(self.n_centroids):
                    mask = (curr_indices == i)
                    if np.any(mask):
                        bin_data = y_row[mask]
                        alpha = 0.5 * (1.0 - step / 20.0)
                        curr_means[i] = (1 - alpha) * np.mean(bin_data) + alpha * np.median(bin_data)
                curr_means.sort()
            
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
