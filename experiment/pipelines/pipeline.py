import numpy as np
import time
from typing import List, Any, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, BaseData, NormalizedVector, QuantizedData, ScaledVector

class QuantizationPipeline:
    def __init__(self, layers: List[ILayer], name: Optional[str] = None):
        self.layers = layers
        self.name = name
        self.trace = []

    def get_method_string(self) -> str:
        return " -> ".join(layer.get_name() for layer in self.layers)

    def quantize(self, data: np.ndarray) -> BaseData:
        self.trace = []
        current = FloatVector(data=data)
        self.trace.append(current)
        for layer in self.layers:
            current = layer.forward(current)
            self.trace.append(current)
        return current

    def dequantize(self, compressed: BaseData) -> np.ndarray:
        current = compressed
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            current = layer.backward(current, trace=self.trace)
            input_state = self.trace[i]
            if current.data.shape != input_state.data.shape:
                current.data = current.data.reshape(input_state.data.shape)
        return current.data

    def get_total_metadata_bits(self, d: int, n: int) -> int:
        return sum(layer.get_metadata_bits(d, n) for layer in self.layers)

    def run_full_cycle(self, data: np.ndarray) -> dict:
        n, d = data.shape
        start_time = time.perf_counter()
        compressed = self.quantize(data)
        quant_time = time.perf_counter() - start_time
        start_time = time.perf_counter()
        reconstructed = self.dequantize(compressed)
        dequant_time = time.perf_counter() - start_time
        if reconstructed.shape != data.shape:
            reconstructed = reconstructed.reshape(data.shape)
        mse = np.mean((data - reconstructed)**2)
        base_bits = 0
        for layer in self.layers:
            if hasattr(layer, 'bit_width'):
                base_bits = layer.bit_width
                break
        metadata_bits = self.get_total_metadata_bits(d, n)
        bpw = base_bits + (metadata_bits / (n * d))
        return {
            "mse": mse, "bpw": bpw, "quant_time": quant_time, "dequant_time": dequant_time,
            "reconstructed": reconstructed, "compressed": compressed,
            "method": self.get_method_string(),
            "name": self.name
        }

class TwoStagePipeline:
    def __init__(self, stage1: QuantizationPipeline, stage2: QuantizationPipeline, name: Optional[str] = None):
        self.stage1 = stage1
        self.stage2 = stage2
        self.name = name

    def get_method_string(self) -> str:
        return f"[{self.stage1.get_method_string()}] + Residual:[{self.stage2.get_method_string()}]"

    def quantize(self, data: np.ndarray) -> tuple:
        comp1 = self.stage1.quantize(data)
        recon1 = self.stage1.dequantize(comp1)
        if recon1.shape != data.shape: recon1 = recon1.reshape(data.shape)
        residual = data - recon1
        comp2 = self.stage2.quantize(residual)
        return (comp1, comp2)

    def dequantize(self, compressed: tuple) -> np.ndarray:
        comp1, comp2 = compressed
        recon1 = self.stage1.dequantize(comp1)
        recon2 = self.stage2.dequantize(comp2)
        if recon1.shape != recon2.shape:
            recon2 = recon2.reshape(recon1.shape)
        return recon1 + recon2

    def run_full_cycle(self, data: np.ndarray) -> dict:
        n, d = data.shape
        start_time = time.perf_counter()
        compressed = self.quantize(data)
        quant_time = time.perf_counter() - start_time
        start_time = time.perf_counter()
        reconstructed = self.dequantize(compressed)
        dequant_time = time.perf_counter() - start_time
        mse = np.mean((data - reconstructed)**2)
        b1 = 0
        for layer in self.stage1.layers:
            if hasattr(layer, 'bit_width'):
                b1 = layer.bit_width
                break
        metadata_bits = self.stage1.get_total_metadata_bits(d, n) + self.stage2.get_total_metadata_bits(d, n)
        bpw = b1 + 1 + (metadata_bits / (n * d))
        return {
            "mse": mse, "bpw": bpw, "quant_time": quant_time, "dequant_time": dequant_time,
            "reconstructed": reconstructed, "compressed": compressed,
            "method": self.get_method_string(),
            "name": self.name
        }
