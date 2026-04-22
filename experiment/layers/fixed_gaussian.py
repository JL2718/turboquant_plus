import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QuantizedData, BaseData, NormalizedVector
from ..codebook import optimal_centroids, nearest_centroid_indices

class FixedGaussianLayer(ILayer[FloatVector, QuantizedData]):
    """Layer that applies quantization using a fixed Gaussian-optimal codebook. Processes 1D data."""
    
    def __init__(self, d_original: int, bit_width: int, norm_correction: bool = True):
        self.d_original = d_original
        self.bit_width = bit_width
        self.centroids = optimal_centroids(bit_width, d_original)
        self.norm_correction = norm_correction

    def forward(self, x: FloatVector) -> QuantizedData:
        # data is expected to be already normalized (unit range-ish)
        data = x.data.flatten()
        indices = nearest_centroid_indices(data, self.centroids)
        return QuantizedData(data=indices, centroids=self.centroids, bit_width=self.bit_width)

    def backward(self, y: QuantizedData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        if isinstance(y, FloatVector):
            return y
        y_hat = self.centroids[y.data]
        return FloatVector(data=y_hat)

    def get_metadata_bits(self, d: int, n: int) -> int:
        return 0
