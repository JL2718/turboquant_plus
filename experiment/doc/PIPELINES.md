# Composing Quantization Pipelines

The `QuantizationPipeline` is the primary orchestrator for transformation layers.

## Basic Composition
Pipelines are created by passing a list of `ILayer` instances to the constructor.

```python
from experiment.layers.normalize import NormalizeLayer
from experiment.layers.rotate import RotateLayer
from experiment.layers.boq import BOQLayer
from experiment.pipelines.pipeline import QuantizationPipeline

pipeline = QuantizationPipeline([
    NormalizeLayer(),
    RotateLayer(d=128),
    BOQLayer(bit_width=4)
])
```

## Running a Full Cycle
The `run_full_cycle(data)` method handles quantization, dequantization, and metric calculation in one call.

```python
# data is (N, D) numpy array
results = pipeline.run_full_cycle(data)

print(f"MSE: {results['mse']}")
print(f"BPW: {results['bpw']}")
print(f"Method: {results['method']}")
```

## Two-Stage (Residual) Pipelines
Algorithm 2 (Standard TurboQuant) uses a primary stage and a secondary stage for the residual. The `TwoStagePipeline` manages this composition.

```python
primary = QuantizationPipeline([...])
residual = QuantizationPipeline([...])

full_algo = TwoStagePipeline(primary, residual)
results = full_algo.run_full_cycle(data)
```

## Data Tracing
The `QuantizationPipeline` maintains an internal `trace` of every intermediate data object produced during the `quantize()` pass. This trace is automatically provided to layers during `dequantize()` for state restoration (e.g., retrieving stored norms).
