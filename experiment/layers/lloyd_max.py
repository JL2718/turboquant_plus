import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QuantizedData, BaseData

class LloydMaxLayer(ILayer[FloatVector, QuantizedData]):
    """Lloyd-Max quantization layer."""
    
    def __init__(self, bit_width: int, n_inits: int = 5, n_refine: int = 20, seed: int = 42):
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.n_inits = n_inits
        self.n_refine = n_refine
        self.rng = np.random.default_rng(seed)

    def forward(self, x: FloatVector) -> QuantizedData:
        data = x.data.flatten()
        centroids = np.linspace(np.min(data), np.max(data), self.n_centroids)
        for step in range(self.n_refine):
            boundaries = (centroids[:-1] + centroids[1:]) / 2.0
            indices = np.digitize(data, boundaries)
            indices = np.clip(indices, 0, self.n_centroids - 1)
            for i in range(self.n_centroids):
                mask = (indices == i)
                if np.any(mask): centroids[i] = np.mean(data[mask])
            centroids.sort()
        return QuantizedData(data=indices, centroids=centroids, bit_width=self.bit_width)

    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        # If input is already dequantized, just return it
        if isinstance(y, FloatVector):
            return y
            
        if not isinstance(y, QuantizedData):
            raise TypeError(f"LloydMaxLayer.backward expects QuantizedData, got {type(y)}")
            
        # Perform lookup
        reconstructed = y.centroids[y.data]
        return FloatVector(data=reconstructed)

    def get_metadata_bits(self, d: int, n: int) -> int:
        return self.n_centroids * 32
