# Transformation Layers Reference

This document describes the individual layers available in the `experiment.layers` module.

## Pre-processing Layers

### `ChannelScaleLayer`
Applies batch-wise channel scaling to dampen heavy-tailed outliers.
*   **Mechanism**: $x' = x / \max(|x|)$ per channel.
*   **Metadata**: Stores $d$ 16-bit scale factors per batch.
*   **Name**: `ChannelScale`

### `NormalizeLayer`
Normalizes vectors by their L2 norm.
*   **Mechanism**: $x' = x / \|x\|_2$.
*   **Metadata**: Stores one 16-bit norm per vector.
*   **Name**: `Normalize`

### `RotateLayer`
Applies a dense, Haar-distributed orthogonal random rotation.
*   **Mechanism**: $y = Rx$.
*   **Metadata**: 0 bits (seed-based).
*   **Name**: `DenseRot`

### `FastRotateLayer`
Applies a structured random rotation using the Fast Walsh-Hadamard Transform.
*   **Mechanism**: $y = D_2 H D_1 x$.
*   **Metadata**: 0 bits.
*   **Name**: `FastRot`

## Quantization Layers

### `KMeansLayer`
Generic Lloyd-Max quantizer with parameterizable centroid functions.
*   **Centroid Functions**: 
    *   `arithmetic_mean`: Standard L2-optimal.
    *   `smsr_centroid`: Bias-Optimal (Square of Mean Square Roots).
    *   `rms_centroid`: Tail-biased (Root Mean Square).
*   **Metadata**: Stores $2^b$ 16-bit centroids per batch.
*   **Name**: `KMeans[type]b`

### `BOQLayer`
A specialized implementation of **Bias-Optimal Quantization**.
*   **Mechanism**: Multi-symmetric K-Means++ init + SMSR centroids.
*   **Metadata**: Stores $2^b$ 16-bit centroids per batch.
*   **Name**: `BOQ`

### `UniformQuantizerLayer`
Standard linear quantization with optional "Direct Bias" dequantization.
*   **Modes**:
    *   `use_bin_mean=True`: Dequantizes using empirical bin means (Standard for BOQ family).
    *   `use_bin_mean=False`: Dequantizes using standard midpoints.
*   **Metadata**: Bin means ($2^b$ floats) or Range (2 floats).

### `FixedGaussianLayer`
Quantizes based on a fixed $N(0, 1/d)$ codebook (Original TurboQuant baseline).
*   **Metadata**: 0 bits (pre-shared).

## Utility Layers

### `ReshapeLayer`
Handles transitions between data shapes (e.g., 2D batch to 1D flat) while preserving type and metadata.

### `QuantizeDequantizeLayer`
A meta-layer that executes a full sub-pipeline and returns the reconstructed float vector. Useful for residual stages.
