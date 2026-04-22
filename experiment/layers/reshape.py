import numpy as np
from typing import List, Optional, Tuple, TypeVar
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData, QuantizedData

T = TypeVar('T', bound=BaseData)

class ReshapeLayer(ILayer[T, T]):
    """Layer that reshapes data (e.g., 2D batch to 1D flat) while preserving type and metadata."""
    
    def __init__(self, target_shape: Tuple):
        self.target_shape = target_shape

    def forward(self, x: T) -> T:
        # Create a new instance of the same class with reshaped data
        new_data = x.data.reshape(self.target_shape)
        
        # Use constructor of the input class to preserve type and other fields
        # (Assuming dataclass-like structure where 'data' is the first arg)
        kwargs = {k: v for k, v in x.__dict__.items() if k != 'data'}
        return x.__class__(data=new_data, **kwargs)

    def backward(self, y: T, trace: Optional[List[BaseData]] = None) -> T:
        # Find the INPUT to this layer in the forward pass to get the original shape
        # QuantizationPipeline.dequantize provides the full trace.
        # We need the state from trace[i] where Li.forward was called.
        
        orig_shape = None
        if trace is not None:
            # The trace provided is specific to the current layer step
            # Pipeline dequantize: current = layer.backward(current, trace=[self.trace[i]])
            # self.trace[i] is the INPUT to Layer i.
            orig_shape = trace[0].data.shape
            
        if orig_shape is None:
            raise ValueError("Original shape not found in trace for ReshapeLayer.")
            
        new_data = y.data.reshape(orig_shape)
        kwargs = {k: v for k, v in y.__dict__.items() if k != 'data'}
        return y.__class__(data=new_data, **kwargs)

    def get_metadata_bits(self, d: int, n: int) -> int:
        return 0
