import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, NormalizedVector, BaseData

class NormalizeLayer(ILayer[FloatVector, NormalizedVector]):
    """Layer that normalizes vectors by their L2 norm."""
    
    def __init__(self, epsilon: float = 1e-10):
        self.epsilon = epsilon

    def forward(self, x: FloatVector) -> NormalizedVector:
        data = x.data
        norms = np.linalg.norm(data, axis=-1, keepdims=True)
        safe_norms = np.where(norms > self.epsilon, norms, 1.0)
        normalized_data = data / safe_norms
        return NormalizedVector(data=normalized_data, norms=safe_norms)

    def backward(self, y: NormalizedVector, trace: Optional[List[BaseData]] = None) -> FloatVector:
        # Try to find norms in input data first
        norms = getattr(y, 'norms', None)
        
        # If missing, look in trace (NormalizeLayer forward output is NormalizedVector)
        if norms is None and trace is not None:
            for item in trace:
                if isinstance(item, NormalizedVector):
                    norms = item.norms
                    break
                    
        if norms is None:
            raise ValueError("Normalization norms not found in data or trace.")
            
        reconstructed_data = y.data * norms
        return FloatVector(data=reconstructed_data)
