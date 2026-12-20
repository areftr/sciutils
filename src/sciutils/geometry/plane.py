from __future__ import annotations

import numpy as np


class Plane:
    normal: np.ndarray
    origin: np.ndarray

    def __init__(
        self,
        normal: np.ndarray | None = None,
        origin: np.ndarray | None = None,
    ) -> None:
        self.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64) if normal is None else normal
        self.origin = np.zeros(3, dtype=np.float64) if origin is None else origin
