import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import NormalizedVector, RotatedVector, BaseData, FloatVector
from ..rotation import random_rotation_dense

class RotateLayer(ILayer[NormalizedVector, RotatedVector]):
    def __init__(self, d: int, seed: int = 42):
        self.d = d
        rng = np.random.default_rng(seed)
        self.rotation_matrix = random_rotation_dense(d, rng)
    def forward(self, x: NormalizedVector) -> RotatedVector:
        return RotatedVector(data=(self.rotation_matrix @ x.data.T).T, rotation_matrix=self.rotation_matrix)
    def backward(self, y: BaseData, trace: Optional[List[BaseData]] = None) -> NormalizedVector:
        matrix = getattr(y, 'rotation_matrix', None)
        if matrix is None and trace is not None:
            for item in trace:
                if isinstance(item, RotatedVector):
                    matrix = item.rotation_matrix
                    break
        if matrix is None: matrix = self.rotation_matrix
        data = y.data.reshape(-1, self.d)
        return NormalizedVector(data=(matrix.T @ data.T).T, norms=None)
    def get_metadata_bits(self, d, n): return 0
    def get_name(self): return "DenseRot"
