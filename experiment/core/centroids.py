import numpy as np

def arithmetic_mean(data: np.ndarray) -> float:
    """Standard L2-optimal mean."""
    if len(data) == 0: return 0.0
    return float(np.mean(data))

def rms_centroid(data: np.ndarray) -> float:
    """Root Mean Square centroid (biased toward tails)."""
    if len(data) == 0: return 0.0
    sign = np.sign(np.mean(data))
    return float(sign * np.sqrt(np.mean(data**2)))

def smsr_centroid(data: np.ndarray) -> float:
    """Square of Mean Square Roots (BOQ/SMSR - biased toward mode)."""
    if len(data) == 0: return 0.0
    sign = np.sign(np.mean(data))
    # Add epsilon for numerical stability in sqrt
    return float(sign * (np.mean(np.sqrt(np.abs(data) + 1e-12)))**2)
