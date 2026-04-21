import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, ScaledVector, BaseData

class ChannelScaleLayer(ILayer[FloatVector, ScaledVector]):
    """Layer that applies batch-wise channel scaling."""
    
    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon

    def forward(self, x: FloatVector) -> ScaledVector:
        data = x.data
        scales = np.max(np.abs(data), axis=0) + self.epsilon
        scaled_data = data / scales
        return ScaledVector(data=scaled_data, scales=scales)

    def backward(self, y: ScaledVector, trace: Optional[List[BaseData]] = None) -> FloatVector:
        scales = getattr(y, 'scales', None)
        if scales is None and trace is not None:
            for item in trace:
                if isinstance(item, ScaledVector):
                    scales = item.scales
                    break
        
        if scales is None:
            raise ValueError("Channel scales not found in data or trace.")
            
        original_data = y.data * scales
        return FloatVector(data=original_data)
