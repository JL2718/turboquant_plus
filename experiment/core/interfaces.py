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
