import numpy as np
from typing import List, Optional, Tuple, Any
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData

class ParallelLayer(ILayer[FloatVector, FloatVector]):
    """Layer that splits channels and processes them through parallel pipelines."""
    
    def __init__(self, splits: List[Tuple[np.ndarray, Any]]):
        """
        Args:
            splits: List of (indices, pipeline) tuples.
        """
        self.splits = splits

    def forward(self, x: FloatVector) -> FloatVector:
        data = x.data
        if data.ndim == 1:
            data = data[np.newaxis, :]
            
        batch_size, d = data.shape
        reconstructed = np.zeros_like(data)
        
        for idx, pipe in self.splits:
            part = data[:, idx]
            comp = pipe.quantize(part)
            recon = pipe.dequantize(comp)
            reconstructed[:, idx] = recon
            
        return FloatVector(data=reconstructed)

    def backward(self, y: FloatVector, trace: Optional[List[BaseData]] = None) -> FloatVector:
        # Since ParallelLayer handles its own quant/dequant in forward (for simplicity),
        # backward is just an identity.
        return y
