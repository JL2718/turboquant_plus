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
        
        # Initial thresholds (will be updated adaptively in quantize)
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

        # Update thresholds adaptively based on the current data (equi-probable bins)
        # This minimizes MSE by allocating more bins to high-density regions.
        y_flat = y.ravel()
        self.thresholds = np.percentile(y_flat, np.linspace(0, 100, self.n_centroids + 1)[1:-1])

        # Use digitize for simple binning
        indices = np.digitize(y, self.thresholds)
        indices = np.clip(indices, 0, self.n_centroids - 1)
        
        # Calculate actual mean for each bin in this batch
        bin_means = np.zeros(self.n_centroids)
        for i in range(self.n_centroids):
            mask = (indices == i)
            if np.any(mask):
                bin_means[i] = np.mean(y[mask])
            else:
                if i == 0:
                    bin_means[i] = self.thresholds[0] - 0.1
                elif i == self.n_centroids - 1:
                    bin_means[i] = self.thresholds[-1] + 0.1
                else:
                    bin_means[i] = (self.thresholds[i-1] + self.thresholds[i]) / 2.0

        if single:
            return indices[0], norms[0], bin_means
        return indices, norms, bin_means

    def dequantize(self, indices: np.ndarray, norms: np.ndarray, bin_means: np.ndarray) -> np.ndarray:
        """Dequantize using the provided bin_means."""
        single = indices.ndim == 1
        if single:
            indices = indices[np.newaxis, :]
            norms = np.array([norms])

        # Reconstruction using bin_means (indices and bin_means are all we need)
        y_hat = bin_means[indices]
        
        # Inverse rotation
        x_hat = (self.rotation.T @ y_hat.T).T
        
        # Rescale
        x_hat = x_hat * norms[:, np.newaxis]
        
        if single:
            return x_hat[0]
        return x_hat
