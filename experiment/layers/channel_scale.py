import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, ScaledVector, BaseData

class ChannelScaleLayer(ILayer[FloatVector, ScaledVector]):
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
        if scales is None: raise ValueError("Scales missing.")
        data = y.data.reshape(-1, len(scales))
        return FloatVector(data=data * scales)
    def get_metadata_bits(self, d, n): return d * 16
    def get_name(self): return "ChannelScale"
