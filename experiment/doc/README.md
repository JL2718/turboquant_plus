# Experiment Module: SOLID Research Platform

Welcome to the documentation for the `experiment` module. This framework provides a modular, type-safe infrastructure for researching and benchmarking KV cache quantization algorithms.

## Quick Start
1.  **Architecture**: Understand the SOLID layering and bidirectional transformation interface in [ARCHITECTURE.md](ARCHITECTURE.md).
2.  **Layers**: Browse the available transformations (Normalization, Rotation, SMSR, etc.) in [LAYERS.md](LAYERS.md).
3.  **Pipelines**: Learn how to compose layers into complex quantization strategies in [PIPELINES.md](PIPELINES.md).
4.  **Metrics**: Read about the Information-Theoretic benchmarks (MSE, BPW, Information Deficit) in [METRICS.md](METRICS.md).

## Core Algorithm: BOQ (Bias-Optimal Quantization)
The primary outcome of our research is the **BOQ** algorithm, which achieves state-of-the-art accuracy by eliminating the "Rotation Penalty" and utilizing **SMSR (Square of Mean Square Roots)** centroids.

The technical and mathematical breakdown of BOQ can be found in the [Analysis README](../../analysis/README.md).
