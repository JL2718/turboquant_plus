from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
from abc import ABC

class BaseData(ABC):
    """Abstract base class for all intermediate representations."""
    data: np.ndarray

@dataclass
class FloatVector(BaseData):
    """Original float data or reconstructed data."""
    data: np.ndarray

@dataclass
class NormalizedVector(BaseData):
    """Data normalized by its norm."""
    data: np.ndarray
    norms: np.ndarray

@dataclass
class ScaledVector(BaseData):
    """Data scaled by channel-wise factors."""
    data: np.ndarray
    scales: np.ndarray

@dataclass
class RotatedVector(BaseData):
    """Data transformed by an orthogonal rotation matrix."""
    data: np.ndarray
    rotation_matrix: np.ndarray

@dataclass
class QuantizedData(BaseData):
    """Data mapped to codebook indices."""
    data: np.ndarray  # This will store the indices
    centroids: np.ndarray

@dataclass
class ResidualVector(BaseData):
    """Residual error after a quantization step."""
    data: np.ndarray
    original_data: np.ndarray  # To reconstruct the sum if needed

@dataclass
class QJLData(BaseData):
    """1-bit sign bits from random projection."""
    data: np.ndarray  # Sign bits {+1, -1}
    norms: np.ndarray # L2 norms of the residual before projection
    projection_matrix: np.ndarray

@dataclass
class CompressedBitstream(BaseData):
    """Final compressed binary representation."""
    data: np.ndarray  # The packed bitstream
    shape: tuple
    bit_width: float # Can be fractional for outlier strategies
    metadata: dict = None

    def bpw(self) -> float:
        """Calculate Bits Per Weight."""
        total_bits = self.data.nbytes * 8
        num_elements = np.prod(self.shape)
        return total_bits / num_elements
