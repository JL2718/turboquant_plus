# SOLID Refactoring Plan: Quantization Experiment Module

## Objective
Refactor the `experiment` module into a highly modular, strongly-typed, layered architecture based on SOLID principles. The design will use abstract interfaces to compose discrete transformation steps into flexible quantization pipelines. This ensures type safety between layers, enables comprehensive tracing of intermediate data, and supports accurate MSE and Bit-Per-Weight (BPW) measurement.

## 1. Core Interfaces & Type Safety (`experiment/core/`)

To enforce type-safe chaining of transformations (e.g., `FloatVector` -> `NormalizedVector`), we define generic interfaces and strongly typed data structures.

### Data Types (`types.py`)
Abstract classes and dataclasses representing the state of the data at each step.
```python
from dataclasses import dataclass
from typing import Generic, TypeVar, Any
import numpy as np
from abc import ABC, abstractmethod

class BaseData(ABC):
    """Abstract base class for all intermediate representations."""
    data: Any

@dataclass
class FloatVector(BaseData):
    data: np.ndarray # Original input

@dataclass
class NormalizedVector(BaseData):
    data: np.ndarray
    norms: np.ndarray # Required for inverse

@dataclass
class RotatedVector(BaseData):
    data: np.ndarray
    rotation_matrix: np.ndarray # Optional metadata for tracing

@dataclass
class QuantizedData(BaseData):
    indices: np.ndarray
    centroids: np.ndarray

@dataclass
class CompressedBitstream(BaseData):
    bitstream: bytes
    shape: tuple
    
    def bpw(self) -> float:
        """Calculate Bits Per Weight."""
        total_bits = len(self.bitstream) * 8
        num_elements = np.prod(self.shape)
        return total_bits / num_elements
```

### Layer Interface (`interfaces.py`)
A generic `ILayer` interface that takes an Input Type (`InT`) and an Output Type (`OutT`). This ensures a layer can only connect to another if `OutT` matches the next layer's `InT`.
```python
InT = TypeVar('InT', bound=BaseData)
OutT = TypeVar('OutT', bound=BaseData)

class ILayer(Generic[InT, OutT], ABC):
    """Abstract interface for a bidirectional transformation layer."""
    
    @abstractmethod
    def forward(self, x: InT) -> OutT:
        """Apply the transformation."""
        pass

    @abstractmethod
    def backward(self, y: OutT) -> InT:
        """Apply the inverse transformation."""
        pass
```

## 2. Layer Implementations (`experiment/layers/`)

Each step in the quantization process becomes a discrete class implementing `ILayer`. They initialize with their specific parameters.

*   **`NormalizeLayer(ILayer[FloatVector, NormalizedVector])`**:
    *   *Init*: `epsilon=1e-6`
    *   *Forward*: Extracts row norms, divides data. Returns `NormalizedVector`.
    *   *Backward*: Multiplies data by stored norms. Returns `FloatVector`.
*   **`RotateLayer(ILayer[NormalizedVector, RotatedVector])`**:
    *   *Init*: `d, seed`
    *   *Forward*: Applies random rotation matrix.
    *   *Backward*: Applies transposed rotation matrix.
*   **`LloydMaxLayer(ILayer[RotatedVector, QuantizedData])`**:
    *   *Init*: `bit_width, n_iterations, init_strategy`
    *   *Forward*: Generates codebook, assigns indices.
    *   *Backward*: Looks up centroids based on indices.
*   **`JLLayer(ILayer[QuantizedData, ...])`**:
    *   *Init*: `target_dim`
    *   *Forward*: Applies Johnson-Lindenstrauss projection to the residual.
*   **`EntropyCodingLayer(ILayer[QuantizedData, CompressedBitstream])`**:
    *   *Forward*: Packs indices and metadata into a binary format.
    *   *Backward*: Unpacks the binary format back into structural data.

## 3. Pipeline Composition (`experiment/pipeline.py`)

The `QuantizationPipeline` manages the instantiation and execution of the layers. It accepts a master configuration dict and dynamically instantiates the required layers, establishing the transformation chain.

```python
class QuantizationPipeline:
    """Composes layers and manages the full quantization/dequantization lifecycle."""
    
    def __init__(self, config: dict):
        # The composition initializes with all parameters and manages its layers
        self.d = config.get("d")
        self.bit_width = config.get("bit_width")
        self.layers = self._build_pipeline(config)

    def _build_pipeline(self, config: dict) -> list[ILayer]:
        # Example chain construction
        return [
            NormalizeLayer(epsilon=1e-6),
            RotateLayer(d=self.d, seed=config.get("seed", 42)),
            LloydMaxLayer(bit_width=self.bit_width, n_iter=20)
        ]

    def compress(self, x: np.ndarray) -> CompressedBitstream:
        """Run the forward pass through all layers."""
        current_data = FloatVector(data=x)
        for layer in self.layers:
            current_data = layer.forward(current_data)
        return current_data

    def decompress(self, compressed: CompressedBitstream) -> np.ndarray:
        """Run the backward pass through all layers in reverse order."""
        current_data = compressed
        for layer in reversed(self.layers):
            current_data = layer.backward(current_data)
        return current_data.data

    def evaluate_mse(self, x: np.ndarray) -> tuple[float, float]:
        """Runs the full pipeline to measure input-to-output MSE and BPW."""
        compressed = self.compress(x)
        x_hat = self.decompress(compressed)
        
        mse = np.mean((x - x_hat) ** 2)
        bpw = compressed.bpw()
        
        return mse, bpw
```

## Advantages of this Architecture
1.  **Single Responsibility**: Each layer only cares about its specific transformation logic.
2.  **Open/Closed**: New quantization techniques (e.g., a new `OutlierExtractionLayer`) can be added without modifying existing code.
3.  **Liskov Substitution / Dependency Inversion**: The pipeline relies on the `ILayer` abstraction, not concrete implementations.
4.  **Type Safety**: The `Generic[InT, OutT]` template ensures that a pipeline constructed with incompatible types (e.g., piping a `RotatedVector` directly into an `EntropyCodingLayer` expecting `QuantizedData`) will fail static type checking (e.g., `mypy`).
5.  **Testability**: Each layer can be tested in isolation for both forward and backward correctness.
6.  **Observability**: By intercepting the data between layers in the `compress` method, we can extract the exact data associated with each step for debugging or analysis.
