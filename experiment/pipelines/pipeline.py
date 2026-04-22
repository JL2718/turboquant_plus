import numpy as np
import time
from typing import List, Any, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData

class QuantizationPipeline:
    """Manages a sequence of transformation layers to perform quantization."""
    
    def __init__(self, layers: List[ILayer]):
        self.layers = layers
        self.trace = []

    def quantize(self, data: np.ndarray) -> BaseData:
        """Run forward pass through all layers."""
        self.trace = []
        current = FloatVector(data=data)
        self.trace.append(current)
        
        for layer in self.layers:
            current = layer.forward(current)
            self.trace.append(current)
            
        return current

    def dequantize(self, compressed: BaseData) -> np.ndarray:
        """Run backward pass through all layers in reverse."""
        current = compressed
        
        for layer in reversed(self.layers):
            current = layer.backward(current, trace=self.trace)
            
        return current.data

    def run_full_cycle(self, data: np.ndarray) -> dict:
        """Run full quantize/dequantize cycle and return metrics."""
        start_time = time.perf_counter()
        compressed = self.quantize(data)
        quant_time = time.perf_counter() - start_time
        
        start_time = time.perf_counter()
        reconstructed = self.dequantize(compressed)
        dequant_time = time.perf_counter() - start_time
        
        mse = np.mean((data - reconstructed)**2)
        
        bpw = 0.0
        if hasattr(compressed, 'bpw'):
            bpw = compressed.bpw()
            
        return {
            "mse": mse,
            "bpw": bpw,
            "quant_time": quant_time,
            "dequant_time": dequant_time,
            "reconstructed": reconstructed,
            "compressed": compressed
        }

class TwoStagePipeline:
    """Algorithm 2: Primary Quantizer + QJL on Residual."""
    
    def __init__(self, stage1: QuantizationPipeline, stage2: QuantizationPipeline):
        self.stage1 = stage1
        self.stage2 = stage2

    def quantize(self, data: np.ndarray) -> tuple:
        # Stage 1
        comp1 = self.stage1.quantize(data)
        recon1 = self.stage1.dequantize(comp1)
        
        # Calculate residual
        residual = data - recon1
        
        # Stage 2 (on residual)
        comp2 = self.stage2.quantize(residual)
        
        return (comp1, comp2)

    def dequantize(self, compressed: tuple) -> np.ndarray:
        comp1, comp2 = compressed
        
        recon1 = self.stage1.dequantize(comp1)
        recon2 = self.stage2.dequantize(comp2)
        
        return recon1 + recon2

    def run_full_cycle(self, data: np.ndarray) -> dict:
        start_time = time.perf_counter()
        compressed = self.quantize(data)
        quant_time = time.perf_counter() - start_time
        
        start_time = time.perf_counter()
        reconstructed = self.dequantize(compressed)
        dequant_time = time.perf_counter() - start_time
        
        mse = np.mean((data - reconstructed)**2)
        
        return {
            "mse": mse,
            "quant_time": quant_time,
            "dequant_time": dequant_time,
            "reconstructed": reconstructed,
            "compressed": compressed
        }
