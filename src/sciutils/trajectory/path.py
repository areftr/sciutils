import numpy as np
from beartype import beartype


@beartype
class GeometricPath:
    name: str
    dim: int

    def __init__(self, name: str, dim: int) -> None:
        if dim <= 0:
            raise ValueError(f"GeometricPath: dim must be positive, got {dim}")
        self.name = name
        self.dim = int(dim)

    def point(self, s: np.float64) -> np.ndarray:
        _ = s
        raise NotImplementedError

    def tangent(self, s: np.float64) -> np.ndarray:
        _ = s
        raise NotImplementedError

    def curvature_vec(self, s: np.float64) -> np.ndarray:
        _ = s
        raise NotImplementedError

    def step_internal(self, s: np.float64) -> None:
        _ = s
        return None


@beartype
class TranslationalPath2D(GeometricPath):
    unit: str

    def __init__(
        self,
        name: str = "trans_path_2d",
        unit: str = "m",
    ) -> None:
        super().__init__(name=name, dim=2)
        self.unit = unit


@beartype
class TranslationalPath3D(GeometricPath):
    unit: str

    def __init__(
        self,
        name: str = "trans_path_3d",
        unit: str = "m",
    ) -> None:
        super().__init__(name=name, dim=3)
        self.unit = unit


PathCurve = GeometricPath
