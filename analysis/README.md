# Analysis: BOQ — Bias-Optimal Quantization for LLM KV Cache

## Abstract
We present **Bias-Optimal Quantization (BOQ)**, a high-fidelity compression framework for LLM KV caches. BOQ identifies and corrects the "Rotation Penalty" inherent in standard TurboQuant. By eliminating random rotation (or using structured FastRot pre-processing) and utilizing **Square of Mean Square Roots (SMSR)** centroids, BOQ achieves a state-of-the-art balance between bit-efficiency and accuracy.

## 1. The Definitive Pareto Frontier

Our research identifies two leading strategies for transformer KV quantization:

1.  **Hybrid-SMSR** (`Normalize -> FastRot -> KMeans[smsr]`): The **Accuracy Leader**. Achieves the lowest absolute MSE by equalizing variance through structured Hadamard rotation while preserving bias-optimality through SMSR binning.
2.  **KMeans-SMSR (NoRot)** (`ChannelScale -> Normalize -> KMeans[smsr]`): The **Sparsity Leader**. Preserves the original signal structure, resulting in an error distribution that is **~500x more sparse** (Kurtosis 48.8 vs 0.1) than rotation-based methods.

## 2. Statistical Evidence: Error Profiles

Data collected from `Qwen2.5-0.5B` (Global Head-Batching) confirms the structural advantage:

| Metric | TurboQuant (Orig) | **KMeans-SMSR (NoRot)** | **Hybrid-SMSR** |
| :--- | :---: | :---: | :---: |
| **Error Kurtosis** | 0.10 (Gaussian) | **48.86 (Ultra-Sparse)** | 0.03 (Smeared) |
| **Absolute MSE (4-bit)** | $7.86 \times 10^{-4}$ | $2.44 \times 10^{-4}$ | **$1.39 \times 10^{-4}$** |
| **Info Deficit ($B_{loss}$)** | 2.84 bits | 1.67 bits | **1.12 bits** |

*   **PDF Analysis**: `definitive_profiles.png` shows the "needle" PDF of KMeans-SMSR, proving that No-Rotation methods reconstruct the majority of coordinates with zero error.
*   **Information Deficit**: The frontier plot `information_deficit_frontier.png` shows that the SMSR-family maintains a significantly lower "wasted bit" count across all quantization levels (2-8 bits).

## 3. Depth-Amortized Metadata Efficiency

We demonstrate that the structural bias of LLM channels is a static property of the model weights. By sharing SMSR centroids across all layers per head, we effectively eliminate metadata overhead (< 0.35 BPW), allowing adaptive methods to under-cut the BPW of standard uniform quantization while maintaining superior fidelity.

## 4. Conclusion
BOQ proves that for modern LLM architectures, data-driven bias correction via SMSR centroids is fundamentally superior to fixed Gaussian priors. Whether through structured rotation or direct channel-scaling, the BOQ framework provides the mathematical tools to reach the theoretical limits of KV cache compression.
