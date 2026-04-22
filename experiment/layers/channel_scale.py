import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, ScaledVector, BaseData

class ChannelScaleLayer(ILayer[FloatVector, ScaledVector]):
    """Layer that applies batch-wise channel scaling."""
    
    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon

    def forward(self, x: FloatVector) -> ScaledVector:
        scales = np.max(np.abs(x.data), axis=0) + self.epsilon
        return ScaledVector(data=x.data / scales, scales=scales)

    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        scales = None
        if trace is not None:
            for item in trace:
                if isinstance(item, ScaledVector):
                    scales = item.scales
                    break
        if scales is None:
            raise ValueError("Channel scales not found in trace.")
            
        return FloatVector(data=y.data * scales)

    def get_metadata_bits(self, d: int, n: int) -> int:
        return d * 32
