import numpy as np
from typing import List, Optional, Tuple, Any
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData

class ParallelLayer(ILayer[FloatVector, FloatVector]):
    """Layer that splits channels and processes them through parallel pipelines."""
    
    def __init__(self, splits: List[Tuple[np.ndarray, Any]]):
        self.splits = splits

    def forward(self, x: FloatVector) -> FloatVector:
        data = x.data
        if data.ndim == 1: data = data[np.newaxis, :]
        batch_size, d = data.shape
        reconstructed = np.zeros_like(data)
        for idx, pipe in self.splits:
            part = data[:, idx]
            comp = pipe.quantize(part)
            recon = pipe.dequantize(comp)
            reconstructed[:, idx] = recon
        return FloatVector(data=reconstructed)

    def backward(self, y: FloatVector, trace: Optional[List[BaseData]] = None) -> FloatVector:
        return y

    def get_metadata_bits(self, d: int, n: int) -> int:
        total_bits = 0
        for idx, pipe in self.splits:
            d_part = len(idx)
            total_bits += pipe.get_total_metadata_bits(d_part, n)
        return total_bits
