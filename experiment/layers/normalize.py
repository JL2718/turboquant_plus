import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, NormalizedVector, BaseData

class NormalizeLayer(ILayer[FloatVector, NormalizedVector]):
    def __init__(self, epsilon: float = 1e-10):
        self.epsilon = epsilon
    def forward(self, x: FloatVector) -> NormalizedVector:
        norms = np.linalg.norm(x.data, axis=-1, keepdims=True)
        safe_norms = np.where(norms > self.epsilon, norms, 1.0)
        return NormalizedVector(data=x.data / safe_norms, norms=safe_norms)
    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        norms = None
        if trace is not None:
            for item in trace:
                if isinstance(item, NormalizedVector):
                    norms = item.norms
                    break
        if norms is None: raise ValueError("Norms missing.")
        data = y.data.reshape(norms.shape[0], -1)
        return FloatVector(data=data * norms)
    def get_metadata_bits(self, d, n): return n * 32
    def get_name(self): return "Normalize"
