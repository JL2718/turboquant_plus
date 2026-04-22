import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QuantizedData, BaseData

class UniformQuantizerLayer(ILayer[FloatVector, QuantizedData]):
    """
    Uniform quantization layer.
    Can dequantize using either fixed uniform levels or empirical bin means.
    """
    
    def __init__(self, bit_width: int, use_bin_mean: bool = True):
        self.bit_width = bit_width
        self.n_centroids = 1 << bit_width
        self.use_bin_mean = use_bin_mean

    def forward(self, x: FloatVector) -> QuantizedData:
        data = x.data.flatten()
        # Uniform centroids between min and max
        centroids = np.linspace(np.min(data), np.max(data), self.n_centroids)
        boundaries = (centroids[:-1] + centroids[1:]) / 2.0
        indices = np.digitize(data, boundaries)
        indices = np.clip(indices, 0, self.n_centroids - 1)
        
        if self.use_bin_mean:
            # Optimal 'Direct Bias' dequantization (Mean of bin)
            recon_centroids = np.zeros(self.n_centroids)
            for i in range(self.n_centroids):
                mask = (indices == i)
                if np.any(mask):
                    recon_centroids[i] = np.mean(data[mask])
                else:
                    recon_centroids[i] = centroids[i]
            return QuantizedData(data=indices.reshape(x.data.shape), centroids=recon_centroids, bit_width=self.bit_width)
        else:
            # Standard uniform reconstruction
            return QuantizedData(data=indices.reshape(x.data.shape), centroids=centroids, bit_width=self.bit_width)

    def backward(self, y: QuantizedData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        if isinstance(y, FloatVector): return y
        return FloatVector(data=y.centroids[y.data])

    def get_metadata_bits(self, d: int, n: int) -> int:
        if self.use_bin_mean:
            # Stores 2^b centroids (16-bit)
            return self.n_centroids * 16
        else:
            # Stores min/max (2x 16-bit) per batch
            return 2 * 16

    def get_name(self) -> str:
        suffix = "Mean" if self.use_bin_mean else "Std"
        return f"Uniform[{suffix}]{self.bit_width}b"
