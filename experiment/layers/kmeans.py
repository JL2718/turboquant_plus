import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer, CentroidFunc
from ..core.types import FloatVector, QuantizedData, BaseData
from ..core.centroids import arithmetic_mean

class KMeansLayer(ILayer[FloatVector, QuantizedData]):
    """
    K-Means quantization layer parameterizable by a centroid function.
    """
    
    def __init__(self, bit_width: int, centroid_func: CentroidFunc = arithmetic_mean, 
                 n_inits: int = 5, n_refine: int = 20, seed: int = 42):
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.centroid_func = centroid_func
        self.n_inits = n_inits
        self.n_refine = n_refine
        self.rng = np.random.default_rng(seed)

    def forward(self, x: FloatVector) -> QuantizedData:
        data = x.data.flatten()
        half = self.n_centroids // 2
        pos_data = data[data > 0]
        if len(pos_data) < half: pos_data = np.abs(data)
        
        best_init_mse = float('inf')
        best_init_means = None
        
        for _ in range(self.n_inits):
            centroids = [self.rng.choice(pos_data)]
            for _ in range(half - 1):
                sub_data = self.rng.choice(pos_data, size=min(len(pos_data), 10000))
                dists = np.min([np.abs(sub_data - c) for c in centroids], axis=0)
                probs = dists**2
                probs_sum = np.sum(probs)
                if probs_sum > 1e-12:
                    probs = probs / probs_sum
                else:
                    probs = np.ones_like(probs) / len(probs)
                centroids.append(self.rng.choice(sub_data, p=probs))
            c_pos = np.array(centroids)
            curr_means = np.sort(np.concatenate([-c_pos, c_pos]))
            
            for _ in range(5):
                row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
                indices = np.digitize(data, row_thresholds)
                indices = np.clip(indices, 0, self.n_centroids - 1)
                for i in range(self.n_centroids):
                    mask = (indices == i)
                    if np.any(mask): curr_means[i] = self.centroid_func(data[mask])
                curr_means.sort()
            
            mse = np.mean((data - curr_means[indices])**2)
            if mse < best_init_mse:
                best_init_mse = mse
                best_init_means = curr_means.copy()

        curr_means = best_init_means
        for step in range(self.n_refine):
            row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
            indices = np.digitize(data, row_thresholds)
            indices = np.clip(indices, 0, self.n_centroids - 1)
            for i in range(self.n_centroids):
                mask = (indices == i)
                if np.any(mask):
                    bin_data = data[mask]
                    target = self.centroid_func(bin_data)
                    alpha = 0.5 * (1.0 - step / float(self.n_refine))
                    curr_means[i] = (1 - alpha) * target + alpha * np.median(bin_data)
            curr_means.sort()
            
        for i in range(self.n_centroids):
            mask = (indices == i)
            if np.any(mask): curr_means[i] = self.centroid_func(data[mask])
            
        return QuantizedData(data=indices.reshape(x.data.shape), centroids=curr_means, bit_width=self.bit_width)

    def backward(self, y: QuantizedData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        if isinstance(y, FloatVector): return y
        return FloatVector(data=y.centroids[y.data])

    def get_metadata_bits(self, d: int, n: int) -> int:
        return self.n_centroids * 16

    def get_name(self):
        func_name = self.centroid_func.__name__.replace("_centroid", "").replace("arithmetic_", "")
        return f"KMeans[{func_name}]{self.bit_width}b"
