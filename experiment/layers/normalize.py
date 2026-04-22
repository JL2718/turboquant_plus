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

    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        norms = getattr(y, 'norms', None)
        if norms is None and trace is not None:
            for item in trace:
                if isinstance(item, NormalizedVector):
                    norms = item.norms
                    break
        
        if norms is None:
            raise ValueError("Normalization norms not found in trace.")
            
        data = y.data
        # data might be flat (N*D) or (N, D). 
        # norms is (N, 1). 
        n = norms.shape[0]
        d = data.size // n
        data_reshaped = data.reshape(n, d)
            
        return FloatVector(data=data_reshaped * norms)

    def get_metadata_bits(self, d: int, n: int) -> int:
        return n * 32
