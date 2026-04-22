import numpy as np
from typing import List, Optional, Callable
from ..core.interfaces import ILayer
from ..core.types import RotatedVector, QuantizedData, BaseData

class WeightedLloydMaxLayer(ILayer[RotatedVector, QuantizedData]):
    """
    Layer that applies Lloyd-Max quantization with Importance-Weighted Centroids.
    
    Biases the centroids towards high-magnitude values to better preserve 
    the 'winners' in the attention operation.
    """
    
    def __init__(self, bit_width: int, n_inits: int = 5, n_refine: int = 20, 
                 seed: int = 42, power: float = 1.0):
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.n_inits = n_inits
        self.n_refine = n_refine
        self.power = power
        self.rng = np.random.default_rng(seed)

    def _get_weighted_mean(self, data: np.ndarray) -> float:
        if len(data) == 0:
            return 0.0
        # Weight by magnitude |x|^p
        weights = np.abs(data)**self.power + 1e-10
        return np.average(data, weights=weights)

    def forward(self, x: RotatedVector) -> QuantizedData:
        data = x.data
        batch_size, head_dim = data.shape
        
        all_indices = np.zeros_like(data, dtype=np.int32)
        all_bin_means = np.zeros((batch_size, self.n_centroids))

        for r in range(batch_size):
            y_row = data[r]
            best_init_mse = float('inf')
            best_init_means = None
            
            # Multi-Symmetric K-Means++ Init
            for _ in range(self.n_inits):
                half = self.n_centroids // 2
                pos_data = y_row[y_row > 0]
                if len(pos_data) < half: pos_data = np.abs(y_row)
                
                centroids = [self.rng.choice(pos_data)]
                for _ in range(half - 1):
                    dists = np.min([np.abs(pos_data - c) for c in centroids], axis=0)
                    probs = dists**2
                    probs_sum = np.sum(probs)
                    probs = probs / probs_sum if probs_sum > 1e-10 else np.ones_like(probs)/len(probs)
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
                        if np.any(mask): 
                            # Use WEIGHTED mean even in fast eval
                            curr_means[i] = self._get_weighted_mean(y_row[mask])
                    curr_means.sort()
                
                mse = np.mean((y_row - curr_means[curr_indices])**2)
                if mse < best_init_mse:
                    best_init_mse = mse
                    best_init_means = curr_means.copy()

            curr_means = best_init_means
            # Deep Refinement
            for step in range(self.n_refine):
                row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                curr_indices = np.digitize(y_row, row_thresholds)
                curr_indices = np.clip(curr_indices, 0, self.n_centroids - 1)
                
                counts = np.bincount(curr_indices, minlength=self.n_centroids)
                for i in range(self.n_centroids):
                    mask = (curr_indices == i)
                    if np.any(mask):
                        bin_data = y_row[mask]
                        # Target is the weighted mean
                        w_mean = self._get_weighted_mean(bin_data)
                        
                        # Blend in median for regularization
                        alpha = 0.5 * (1.0 - step / float(self.n_refine))
                        curr_means[i] = (1 - alpha) * w_mean + alpha * np.median(bin_data)
                    else:
                        most_pop = np.argmax(counts)
                        if counts[most_pop] > 1:
                            pop_data = y_row[curr_indices == most_pop]
                            med = np.median(pop_data)
                            curr_means[most_pop] = self._get_weighted_mean(pop_data[pop_data < med])
                            curr_means[i] = self._get_weighted_mean(pop_data[pop_data >= med])
                            counts[most_pop] = 0
                        else:
                            curr_means[i] = (row_thresholds[i-1] + row_thresholds[i]) / 2.0 if 0 < i < self.n_centroids-1 else row_thresholds[0]-1e-6
                curr_means.sort()
            
            # Final assignment (Weighted Mean)
            for i in range(self.n_centroids):
                mask = (curr_indices == i)
                if np.any(mask):
                    curr_means[i] = self._get_weighted_mean(y_row[mask])
            
            all_indices[r] = curr_indices
            all_bin_means[r] = curr_means

        return QuantizedData(data=all_indices, centroids=all_bin_means)

    def backward(self, y: QuantizedData, trace: Optional[List[BaseData]] = None) -> RotatedVector:
        indices, centroids = y.data, y.centroids
        if centroids is None and trace is not None:
            for item in trace:
                if isinstance(item, QuantizedData):
                    centroids = item.centroids
                    break
        batch_size = indices.shape[0]
        rows = np.arange(batch_size)[:, np.newaxis]
        reconstructed_data = centroids[rows, indices]
        return RotatedVector(data=reconstructed_data, rotation_matrix=None)
