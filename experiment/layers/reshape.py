import numpy as np
from typing import List, Optional, Tuple, TypeVar
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData

T = TypeVar('T', bound=BaseData)

class ReshapeLayer(ILayer[T, T]):
    def __init__(self, target_shape: Tuple):
        self.target_shape = target_shape
    def forward(self, x: T) -> T:
        new_data = x.data.reshape(self.target_shape)
        kwargs = {k: v for k, v in x.__dict__.items() if k != 'data'}
        return x.__class__(data=new_data, **kwargs)
    def backward(self, y: T, trace: Optional[List[BaseData]] = None) -> T:
        orig_shape = trace[0].data.shape
        new_data = y.data.reshape(orig_shape)
        kwargs = {k: v for k, v in y.__dict__.items() if k != 'data'}
        return y.__class__(data=new_data, **kwargs)
    def get_metadata_bits(self, d, n): return 0
    def get_name(self): return f"Reshape{self.target_shape}"
