import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import RotatedVector, QuantizedData, BaseData
from ..codebook import optimal_centroids, nearest_centroid_indices

class FixedGaussianLayer(ILayer[RotatedVector, QuantizedData]):
    """Layer that applies quantization using a fixed Gaussian-optimal codebook."""
    
    def __init__(self, d: int, bit_width: int, norm_correction: bool = True):
        self.d = d
        self.bit_width = bit_width
        self.centroids = optimal_centroids(bit_width, d)
        self.norm_correction = norm_correction

    def forward(self, x: RotatedVector) -> QuantizedData:
        data = x.data
        indices = nearest_centroid_indices(data, self.centroids)
        return QuantizedData(data=indices, centroids=self.centroids)

    def backward(self, y: QuantizedData, trace: Optional[List[BaseData]] = None) -> RotatedVector:
        indices = y.data
        # Use centroids from object if present, else use own
        centroids = y.centroids if y.centroids is not None else self.centroids
        
        # Look up centroids in the rotated domain.
        y_hat = centroids[indices]

        # In the normalized domain (grp_norm = 1), norm_correction simplifies 
        # to re-normalizing y_hat back to unit norm.
        if self.norm_correction:
            y_hat_norms = np.linalg.norm(y_hat, axis=-1, keepdims=True)
            y_hat_norms = np.where(y_hat_norms > 1e-10, y_hat_norms, 1.0)
            y_hat = y_hat / y_hat_norms
        
        return RotatedVector(data=y_hat, rotation_matrix=None)
