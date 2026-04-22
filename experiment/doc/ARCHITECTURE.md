# Experiment Architecture: SOLID Quantization

The `experiment` module is designed as a modular, type-safe framework for research into high-fidelity quantization. It follows SOLID principles to ensure that every transformation is discrete, testable, and composable.

## 1. Core Principles

### Single Responsibility
Each transformation (e.g., Normalization, Rotation, Binning) is implemented as a standalone **Layer**. A layer does exactly one thing and knows how to invert itself.

### Bidirectional Transformations (`ILayer`)
Every layer implements the `ILayer[InT, OutT]` interface, requiring two methods:
*   `forward(x)`: Quantization direction (Float -> Compressed).
*   `backward(y)`: Dequantization direction (Compressed -> Float).

### Type-Safe Chaining
We use Python Generics and a hierarchy of `BaseData` classes (e.g., `FloatVector`, `QuantizedData`) to ensure that layers can only be composed if their output and input types are compatible. This prevents logical errors like attempting to rotate already-quantized indices.

## 2. State Management: The Trace
Quantization is often stateful (e.g., you need the norms from the forward pass to dequantize in the backward pass). 

The `QuantizationPipeline` maintains a **Trace**—a list of the data objects produced at every step of the forward pass. When `dequantize` is called, the pipeline provides the relevant trace elements to each layer's `backward` method, allowing for bit-perfect reconstruction of stateful steps (like normalization and scaling).

## 3. Directory Structure

*   `core/`: Abstract interfaces and shared data types.
*   `layers/`: Concrete implementations of quantization primitives.
*   `pipelines/`: Composition logic for complex, multi-stage algorithms.
*   `doc/`: Technical documentation and mathematical analysis.
