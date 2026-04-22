# TorchQuant Research Workflow & Experiment Design

## Overview
The `torchquant` repository standardizes quantization research into a strict, interface-driven workflow:
1.  **Pipelines (`pipelines/`)**: Compose `ILayer` components into a full quantization strategy.
2.  **Analysis (`analysis/`)**: Mathematical definitions of `IMetricObjective` (MSE, BPW, Kurtosis, Info Deficit).
3.  **Benchmarks (`benchmarks/`)**: Implementations of `IBenchmark` that provide data (synthetic or real model tensors), run pipelines, and pass raw results to `analysis/` modules.
4.  **Experiments (`experiments/`)**: The highest-level orchestration. They instantiate specific pipelines, attach them to a benchmark, execute the suite, and serialize the resulting metrics to logs for decision-making.

## 1. Core Interfaces

### `IMetricObjective` (in `analysis/metrics.py`)
A mathematical function that takes raw original and reconstructed tensors, along with metadata (like BPW), and produces a specific scalar metric.
*   **Examples**: `MSEObjective`, `InformationDeficitObjective`, `KurtosisObjective`.

### `IBenchmark` (in `benchmarks/base.py`)
An interface responsible for yielding evaluation data and structuring the execution of a pipeline.
*   `get_data() -> torch.Tensor`: Returns the calibration or validation batch.
*   `evaluate(pipeline: QuantizationPipeline) -> Dict[str, float]`: Runs the pipeline, collects timing and raw reconstruction data, and applies a registered suite of `IMetricObjective`s.

### `IExperiment` (in `experiments/base.py`)
Orchestrates the entire process.
*   Defines the set of `QuantizationPipeline` configurations to compare.
*   Instantiates the required `IBenchmark` (e.g., `SyntheticBenchmark`, `QwenBenchmark`).
*   Runs the benchmark over all pipelines.
*   Logs the resulting matrix of metrics to `data/results/` for future analysis.

## 2. Implementation Steps

1.  **Define Analysis**: Implement `IMetricObjective` and its concrete classes.
2.  **Define Benchmarks**: Implement `IBenchmark`, `SyntheticBenchmark`, and `RealModelBenchmark`.
3.  **Define Experiments**: Implement the base `IExperiment` class and the `LegacyComparisonExperiment` to validate the new architecture against the old numpy baseline.
4.  **Integration Testing**: Verify the entire chain runs correctly and matches the prior theoretical conclusions.
