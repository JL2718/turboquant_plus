from abc import ABC, abstractmethod
from typing import Generic, TypeVar, List, Optional
from .types import BaseData

InT = TypeVar('InT', bound=BaseData)
OutT = TypeVar('OutT', bound=BaseData)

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
        """
        Calculate the number of metadata bits stored by this layer.
        Args:
            d: Dimension of the vectors.
            n: Number of vectors in the batch.
        """
        pass
