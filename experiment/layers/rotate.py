import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import NormalizedVector, RotatedVector, BaseData, FloatVector
from ..rotation import random_rotation_dense

class RotateLayer(ILayer[NormalizedVector, RotatedVector]):
    """Layer that applies an orthogonal random rotation."""
    
    def __init__(self, d: int, seed: int = 42):
        self.d = d
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.rotation_matrix = random_rotation_dense(d, rng)

    def forward(self, x: NormalizedVector) -> RotatedVector:
        rotated_data = (self.rotation_matrix @ x.data.T).T
        return RotatedVector(data=rotated_data, rotation_matrix=self.rotation_matrix)

    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> NormalizedVector:
        matrix = getattr(y, 'rotation_matrix', None)
        if matrix is None and trace is not None:
            for item in trace:
                if isinstance(item, RotatedVector):
                    matrix = item.rotation_matrix
                    break
        if matrix is None:
            matrix = self.rotation_matrix
            
        data = y.data
        # Ensure data is correctly shaped for matrix multiply (N, D)
        if data.ndim == 1:
            data = data.reshape(-1, self.d)
            
        original_data = (matrix.T @ data.T).T
        return NormalizedVector(data=original_data, norms=None)

    def get_metadata_bits(self, d: int, n: int) -> int:
        return 0
