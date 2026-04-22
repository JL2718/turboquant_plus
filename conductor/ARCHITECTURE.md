# TorchQuant Architecture & Transition Plan

## Overview
`torchquant` is the PyTorch-native, highly optimized, and modular successor to the NumPy-based `experiment` module. It serves as an independent, standalone repository (initially a git submodule) dedicated to researching, benchmarking, and publishing high-fidelity KV cache quantization methods (specifically BOQ and FastRot-BOQ).

## Objectives
1. **PyTorch Ecosystem**: Fully transition all operations to `torch.Tensor` for GPU acceleration, autodiff compatibility (if later needed), and deep learning framework integration.
2. **SOLID Principles**: Maintain strict adherence to SOLID design, enabling rapid, type-safe experimentation with new quantization layers and composite pipelines.
3. **Reproducibility**: Ensure bit-exact or numerically equivalent results with the legacy numpy `experiment` module during transition, backed by a robust suite of property and integration tests.
4. **Research Independence**: Provide a self-contained environment with its own benchmarks, analysis tools, and documentation, ready to be split off into its own repository.

## 1. Directory Structure

The repository maintains a flat, intuitive hierarchy:

*   `types.py`: Defines all strongly-typed generic data containers (e.g., `FloatVector`, `QuantizedData`) and the abstract layer interfaces (`ILayer`).
*   `layers/`: Contains individual layer implementations (e.g., `normalize.py`, `boq.py`, `fastrot.py`). Each file *must* contain the layer class and its specific, isolated unit tests.
*   `mocks/`: Interfaces and generators for dummy data, calibration batches, and mock interfaces for testing.
*   `pipelines/`: Logic for composing layers into sequential or residual pipelines.
*   `tests/`: Comprehensive integration tests. Contains tests for:
    *   **Equivalence**: `torchquant` vs legacy `experiment` module.
    *   **Properties**: MSE bias, Inner Product bias, Centroid symmetry, One-hot vector recovery, etc.
*   `benchmarks/`: Performance and rate-distortion benchmarking scripts on real LLM tensors.
*   `experiments/`: Scripts for parameter sweeps, ablation studies, and hyperparameter tuning.
*   `analysis/`: Plotting, statistical summaries, and result visualization.
*   `data/`: Storage for small calibration datasets or extracted test tensors.
*   `doc/`: Technical documentation of layers, math, and architecture.
*   `references/`: Relevant literature, PDFs, and links.
*   `paper/`: Drafts, LaTeX source, and figures for academic publication.

## 2. Core Architecture Principles (SOLID + PyTorch)

### A. Single Responsibility & PyTorch Modules
Every transformation is an isolated class inheriting from both a generic template and `torch.nn.Module`.
*   A layer handles *only* one operation (e.g., `NormalizeLayer` only handles L2 normalization).
*   If a layer requires state (e.g., baked centroids or scales), they are registered as `nn.Parameter` (if trainable/tunable) or `register_buffer` (if static metadata).

### B. Bidirectional Interfaces & Type Safety
The `ILayer` interface requires generic typing (`InT`, `OutT`) to enforce type-safe chaining.
```python
class ILayer(nn.Module, Generic[InT, OutT], ABC):
    @abstractmethod
    def forward(self, x: InT) -> OutT:
        """Quantization direction."""
        pass
        
    @abstractmethod
    def dequantize(self, y: OutT, trace: Optional[List[BaseData]] = None) -> InT:
        """Reconstruction direction. Uses trace for state retrieval if dynamic."""
        pass

    @abstractmethod
    def get_metadata_bits(self, d: int, n: int) -> int:
        pass
```

### C. State Tracing & Pipeline Composition
Just like the legacy module, the `QuantizationPipeline` manages a `trace` of the forward pass. During `dequantize`, layers that extract dynamic metadata (like batch-wise channel scales) retrieve their specific state from the trace.

## 3. Testing Strategy

### Temporary Equivalence Tests
During the transition, we will cross-validate the PyTorch implementations against the NumPy `experiment` module using fixed seeds and identical input tensors to ensure a seamless migration without regression.

### Permanent Property Tests
Beyond equivalence, `torchquant` enforces mathematical invariants via property testing:
1.  **MSE Bias**: `mean(x - x_hat) == 0` (The quantizer is unbiased).
2.  **Inner Product Bias**: `mean((q @ x) - (q @ x_hat)) == 0` for random Gaussian queries `q`.
3.  **Centroid Symmetry**: For zero-centered data, the optimized centroids should be symmetric around zero (`C == -C`).
4.  **One-Hot Recovery**: Ensuring the pipeline doesn't crash or behave pathologically on extreme sparsity (one-hot vectors).
5.  **Metadata Overhead Validation**: Automated checks verifying the layer's `get_metadata_bits()` exactly matches the serialized byte size of its parameters.

## 4. Agent Instructions (`AGENT.md`)
The repository will contain an `AGENT.md` file instructing future coding agents on the strict architectural rules, the test-driven development cycle, and the prohibition of monolithic "god classes." Every new feature must be accompanied by its layer-specific test and integrated into the broader property test suite.
