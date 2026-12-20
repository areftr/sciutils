import numpy as np
from beartype import beartype


@beartype
class ReferenceSignal:
    name: str
    dim: int
    unit: str

    def __init__(
        self,
        name: str = "ref_sig",
        dim: int = 1,
        unit: str = "",
    ) -> None:
        if dim <= 0:
            raise ValueError(f"ReferenceSignal: dim must be positive, got {dim}")
        self.name = name
        self.dim = int(dim)
        self.unit = unit

    def value(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def deriv(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def deriv2(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def step_internal(self, t: np.float64) -> None:
        _ = t
        return None
