from dataclasses import dataclass
from typing import Any, Optional, Tuple
import numpy as np
from abc import ABC

class BaseData(ABC):
    """Abstract base class for all intermediate representations."""
    data: np.ndarray

@dataclass
class FloatVector(BaseData):
    """Float data (can be any shape)."""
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
    rotation_matrix: Optional[np.ndarray] = None

@dataclass
class QuantizedData(BaseData):
    """Data mapped to codebook indices."""
    data: np.ndarray  # Indices
    centroids: np.ndarray
    bit_width: int

@dataclass
class QJLData(BaseData):
    """1-bit sign bits from random projection."""
    data: np.ndarray  # Sign bits {+1, -1}
    norms: np.ndarray # L2 norms of the residual before projection
    projection_matrix: np.ndarray
