"""BiasedDequant: Hypothesis test for biasing dequant values with bin means.

Goal: Test if using the actual mean value in each bin for dequantization
improves accuracy over standard TurboQuant.
"""

import numpy as np
from .rotation import random_rotation_dense
from .codebook import optimal_centroids

class BiasedDequant:
    """A quantizer that tracks the actual mean of values in each bin during quantization."""

    def __init__(self, d: int, bit_width: int, seed: int = 42):
        self.d = d
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.rng = np.random.default_rng(seed)
        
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
        
        # After removing rotation, values might be larger/smaller
        sigma = 1.0 / np.sqrt(self.d)

        for r in range(batch_size):
            y_row = y[r]
            
            # Generate many varied initializations
            inits = []
            # 1. Percentile-based (coarse to fine)
            for p in [0, 0.1, 0.5, 1, 2, 5, 10, 20]:
                inits.append(np.linspace(np.percentile(y_row, p), np.percentile(y_row, 100 - p), self.n_centroids + 1)[1:-1])
            
            # 2. Equi-probable at different granularities
            inits.append(np.percentile(y_row, np.linspace(0, 100, self.n_centroids + 1)[1:-1]))
            inits.append(np.percentile(y_row, np.linspace(1, 99, self.n_centroids + 1)[1:-1]))
            
            # 2b. Log-Equiprobable (symmetric)
            y_abs = np.abs(y_row)
            y_abs = y_abs[y_abs > 1e-10]
            if len(y_abs) > 0:
                log_p = np.percentile(np.log(y_abs), np.linspace(0, 100, self.n_centroids // 2 + 1))
                log_thresholds = np.exp(log_p[1:-1])
                combined = np.sort(np.concatenate([-log_thresholds, [0], log_thresholds]))
                if len(combined) == self.n_centroids - 1:
                    inits.append(combined)
            
            # 3. Random samples as centroids (thresholds as midpoints)
            for s in range(5):
                seeds = self.rng.choice(y_row, self.n_centroids, replace=False)
                seeds.sort()
                # Ensure unique and strictly increasing thresholds
                thresholds = (seeds[:-1] + seeds[1:]) / 2.0
                if len(np.unique(thresholds)) < len(thresholds):
                    thresholds = np.linspace(thresholds[0], thresholds[-1], len(thresholds))
                inits.append(thresholds)
            
            # 4. Gaussian-optimal (standard N(0, 1/d) assumption)
            inits.append(np.linspace(-3 * sigma, 3 * sigma, self.n_centroids + 1)[1:-1])

            best_init_mse = float('inf')
            best_init_thresholds = None
            
            # Phase 1: Fast evaluation of initializations (10 steps)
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
                            curr_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0 if i > 0 and i < self.n_centroids-1 else row_thresholds[0]-1e-6
                    curr_means.sort()
                    row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                
                y_hat = curr_means[curr_indices]
                mse = np.mean((y_row - y_hat) ** 2)
                if mse < best_init_mse:
                    best_init_mse = mse
                    best_init_thresholds = start_thresholds.copy()

            # Phase 2: Refine the best initialization (100 steps)
            row_thresholds = best_init_thresholds.copy()
            curr_means = np.zeros(self.n_centroids)
            for _ in range(100):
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
