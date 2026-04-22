from abc import ABC, abstractmethod
from typing import Generic, TypeVar, List, Optional, Callable
from .types import BaseData
import numpy as np

InT = TypeVar('InT', bound=BaseData)
OutT = TypeVar('OutT', bound=BaseData)

# Type for centroid calculation functions: (data) -> centroid_value
CentroidFunc = Callable[[np.ndarray], float]

class ILayer(Generic[InT, OutT], ABC):
    """Abstract interface for a bidirectional transformation layer."""
    
    @abstractmethod
    def forward(self, x: InT) -> OutT:
        """Apply the transformation."""
        pass

    @abstractmethod
    def backward(self, y: OutT, trace: Optional[List[BaseData]] = None) -> InT:
        """Apply the inverse transformation."""
        pass

    @abstractmethod
    def get_metadata_bits(self, d: int, n: int) -> int:
        """Calculate the number of metadata bits stored by this layer."""
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return a descriptive name for this layer."""
        pass
