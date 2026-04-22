import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData

class QuantizeDequantizeLayer(ILayer[FloatVector, FloatVector]):
    """
    A 'Meta-Layer' that runs a full quantization pipeline and returns the reconstruction.
    Used for keeping the data in the FloatVector domain while performing 
    nested transformations (like parallel processing or residuals).
    """
    
    def __init__(self, pipeline: Any):
        self.pipeline = pipeline

    def forward(self, x: FloatVector) -> FloatVector:
        # Run full quantize-dequantize cycle
        # Note: We must store the results of THIS quantization for the backward pass
        # so that it matches exactly.
        compressed = self.pipeline.quantize(x.data)
        reconstructed = self.pipeline.dequantize(compressed)
        return FloatVector(data=reconstructed)

    def backward(self, y: FloatVector, trace: Optional[List[BaseData]] = None) -> FloatVector:
        # Since dequantization is done in forward, backward is identity
        return y

    def get_metadata_bits(self, d: int, n: int) -> int:
        return self.pipeline.get_total_metadata_bits(d, n)

from typing import Any
