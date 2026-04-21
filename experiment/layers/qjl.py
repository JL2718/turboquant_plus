import numpy as np
from typing import List, Optional
from ..core.interfaces import ILayer
from ..core.types import FloatVector, QJLData, BaseData

QJL_CONST = np.sqrt(np.pi / 2)

class QJLLayer(ILayer[FloatVector, QJLData]):
    """Layer that applies Quantized Johnson-Lindenstrauss 1-bit quantization."""
    
    def __init__(self, d: int, seed: int = 123):
        self.d = d
        self.seed = seed
        rng = np.random.default_rng(seed)
        # Random projection matrix S ∈ R^(d×d), entries ~ N(0,1)
        self.S = rng.standard_normal((d, d))

    def forward(self, x: FloatVector) -> QJLData:
        data = x.data
        if data.ndim == 1:
            data = data[np.newaxis, :]
            
        norms = np.linalg.norm(data, axis=1)
        projected = (self.S @ data.T).T
        signs = np.sign(projected).astype(np.int8)
        signs[signs == 0] = 1
        
        return QJLData(data=signs, norms=norms, projection_matrix=self.S)

    def backward(self, y: QJLData, trace: Optional[List[BaseData]] = None) -> FloatVector:
        signs = y.data.astype(np.float64)
        norms = y.norms
        matrix = y.projection_matrix if y.projection_matrix is not None else self.S
        
        # x̃_qjl = √(π/2) / d · γ · S^T @ signs
        reconstructed = (matrix.T @ signs.T).T
        scale = QJL_CONST / self.d * norms
        reconstructed *= scale[:, np.newaxis]
        
        return FloatVector(data=reconstructed)
