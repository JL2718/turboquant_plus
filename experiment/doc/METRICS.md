# Evaluation Metrics

The experiment module uses three primary metrics to evaluate the performance and efficiency of a quantization strategy.

## 1. Mean Squared Error (MSE)
Standard metric for reconstruction fidelity. 
$$\text{MSE} = \frac{1}{N} \sum_{i=1}^N (x_i - \hat{x}_i)^2$$
*   **Lower is better.**

## 2. Bits Per Weight (BPW)
The total memory footprint of the quantized data, including all metadata (norms, scales, centroids).
$$\text{BPW} = \text{Target Bits} + \frac{\text{Metadata Bits}}{N \cdot D}$$
*   **Optimization Goal**: Minimizing BPW while maximizing accuracy.

## 3. Information Retrieval Deficit ($B_{loss}$)
A theory-based metric representing the gap between the bits stored and the bits of information successfully recovered. 
Based on Shannon's rate-distortion theory for a Gaussian source:
$$I_{\text{recovered}} = \frac{1}{2} \log_2\left(\frac{\text{Var}(x)}{\text{MSE}}\right)$$
$$B_{\text{loss}} = \text{BPW} - I_{\text{recovered}}$$

*   **Interpretation**: $B_{loss}$ represents "wasted bits."
*   **Super-Resolution**: A negative $B_{loss}$ indicates that the quantizer is effectively utilizing non-Gaussian structural priors to recover more information than the theoretical Gaussian limit.

## 4. Quantization Efficiency ($\eta$)
Normalized productivity of each bit stored.
$$\eta = \frac{\log_{10}(1/\text{MSE})}{\text{BPW}}$$
*   **Higher is better.** Measures the magnitude of precision (decibels/10) recovered per bit.
