import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QuantizedData, BaseData

class BOQLayer(ILayer[FloatVector, QuantizedData]):
    """BOQ quantization layer."""
    
    def __init__(self, bit_width: int, n_inits: int = 5, n_refine: int = 20, seed: int = 42):
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.n_inits = n_inits
        self.n_refine = n_refine
        self.rng = np.random.default_rng(seed)

    def _calculate_smsr_centroid(self, data: np.ndarray) -> float:
        if len(data) == 0: return 0.0
        sign = np.sign(np.mean(data))
        return sign * (np.mean(np.sqrt(np.abs(data) + 1e-12)))**2

    def forward(self, x: FloatVector) -> QuantizedData:
        data = x.data.flatten()
        half = self.n_centroids // 2
        pos_data = data[data > 0]
        if len(pos_data) < half: pos_data = np.abs(data)
        centroids = [self.rng.choice(pos_data)]
        for _ in range(half - 1):
            sub_data = self.rng.choice(pos_data, size=min(len(pos_data), 10000))
            dists = np.min([np.abs(sub_data - c) for c in centroids], axis=0)
            probs = dists**2 / (np.sum(dists**2) + 1e-10)
            centroids.append(self.rng.choice(sub_data, p=probs))
        c_pos = np.array(centroids)
        curr_means = np.sort(np.concatenate([-c_pos, c_pos]))
        for step in range(self.n_refine):
            row_thresholds = (curr_means[:-1] + curr_means[1:]) / 2.0
            indices = np.digitize(data, row_thresholds)
            indices = np.clip(indices, 0, self.n_centroids - 1)
            for i in range(self.n_centroids):
                mask = (indices == i)
                if np.any(mask): curr_means[i] = self._calculate_smsr_centroid(data[mask])
            curr_means.sort()
        return QuantizedData(data=indices, centroids=curr_means, bit_width=self.bit_width)

    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        if isinstance(y, FloatVector):
            return y
        if not isinstance(y, QuantizedData):
            raise TypeError(f"BOQLayer.backward expects QuantizedData, got {type(y)}")
        return FloatVector(data=y.centroids[y.data])

    def get_metadata_bits(self, d: int, n: int) -> int:
        return self.n_centroids * 16

    def get_name(self):
        return f"BOQ{self.bit_width}b"
