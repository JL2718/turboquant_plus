import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QuantizedData, BaseData
from ..codebook import nearest_centroid_indices

class FixedCodebookLayer(ILayer[FloatVector, QuantizedData]):
    """
    Layer that applies quantization using a fixed, shared codebook.
    Matches the 'parameter-free' nature of original TurboQuant's second stage.
    """
    
    def __init__(self, centroids: np.ndarray, bit_width: int):
        self.centroids = centroids
        self.bit_width = bit_width

    def forward(self, x: FloatVector) -> QuantizedData:
        data = x.data.flatten()
        indices = nearest_centroid_indices(data, self.centroids)
        return QuantizedData(data=indices, centroids=self.centroids, bit_width=self.bit_width)

    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        if isinstance(y, FloatVector): return y
        return FloatVector(data=self.centroids[y.data])

    def get_metadata_bits(self, d: int, n: int) -> int:
        # Pre-shared codebook, 0 bits per batch
        return 0
