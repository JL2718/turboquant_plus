import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QuantizedData, BaseData
from ..codebook import optimal_centroids, nearest_centroid_indices

class FixedGaussianLayer(ILayer[FloatVector, QuantizedData]):
    def __init__(self, d_original: int, bit_width: int, norm_correction: bool = True):
        self.d_original = d_original
        self.bit_width = bit_width
        self.centroids = optimal_centroids(bit_width, d_original)
        self.norm_correction = norm_correction
    def forward(self, x: FloatVector) -> QuantizedData:
        data = x.data.flatten()
        indices = nearest_centroid_indices(data, self.centroids)
        return QuantizedData(data=indices, centroids=self.centroids, bit_width=self.bit_width)
    def backward(self, y: QuantizedData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        if isinstance(y, FloatVector): return y
        return FloatVector(data=self.centroids[y.data])
    def get_metadata_bits(self, d, n): return 0
    def get_name(self): return f"FixedGauss{self.bit_width}b"
