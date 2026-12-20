import numpy as np
from beartype import beartype


@beartype
class Trajectory:
    name: str
    dim: int
    unit: str
    vel_unit: str
    acc_unit: str

    def __init__(
        self,
        name: str,
        dim: int,
        unit: str = "",
        vel_unit: str = "",
        acc_unit: str = "",
    ) -> None:
        if dim <= 0:
            raise ValueError(f"Trajectory: dim must be positive, got {dim}")
        self.name = name
        self.dim = int(dim)
        self.unit = unit
        self.vel_unit = vel_unit
        self.acc_unit = acc_unit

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

    def ref(self, t: np.float64) -> np.ndarray:
        result = self.value(t)
        return result

    def ref_d(self, t: np.float64) -> np.ndarray:
        result = self.deriv(t)
        return result

    def ref_dd(self, t: np.float64) -> np.ndarray:
        result = self.deriv2(t)
        return result

    def describe(self) -> str:
        u = f", unit={self.unit}" if self.unit != "" else ""
        return f"{self.dim}D trajectory ({self.name}{u})"


@beartype
class TranslationalKinematicTrajectory(Trajectory):
    acc_continuous: bool

    def __init__(
        self,
        name: str,
        dim: int,
        acc_continuous: bool = True,
        unit: str = "m",
        vel_unit: str = "m/s",
        acc_unit: str = "m/s^2",
    ) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(
                f"TranslationalKinematicTrajectory: dim must be 1, 2, or 3, got {dim}"
            )
        super().__init__(
            name=name,
            dim=dim,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )
        self.acc_continuous = acc_continuous

    def pos(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def vel(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def acc(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def value(self, t: np.float64) -> np.ndarray:
        result = self.pos(t)
        return result

    def deriv(self, t: np.float64) -> np.ndarray:
        result = self.vel(t)
        return result

    def deriv2(self, t: np.float64) -> np.ndarray:
        result = self.acc(t)
        return result

    def describe(self) -> str:
        u = f", unit={self.unit}" if self.unit != "" else ""
        return f"{self.dim}D translational kinematic trajectory ({self.name}{u})"


@beartype
class TranslationalKinematicTrajectory1D(TranslationalKinematicTrajectory):
    def __init__(
        self,
        name: str = "trans_1d",
        acc_continuous: bool = True,
        unit: str = "m",
        vel_unit: str = "m/s",
        acc_unit: str = "m/s^2",
    ) -> None:
        super().__init__(
            name=name,
            dim=1,
            acc_continuous=acc_continuous,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )


@beartype
class TranslationalKinematicTrajectory2D(TranslationalKinematicTrajectory):
    def __init__(
        self,
        name: str = "trans_2d",
        acc_continuous: bool = True,
        unit: str = "m",
        vel_unit: str = "m/s",
        acc_unit: str = "m/s^2",
    ) -> None:
        super().__init__(
            name=name,
            dim=2,
            acc_continuous=acc_continuous,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )


@beartype
class TranslationalKinematicTrajectory3D(TranslationalKinematicTrajectory):
    def __init__(
        self,
        name: str = "trans_3d",
        acc_continuous: bool = True,
        unit: str = "m",
        vel_unit: str = "m/s",
        acc_unit: str = "m/s^2",
    ) -> None:
        super().__init__(
            name=name,
            dim=3,
            acc_continuous=acc_continuous,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )


@beartype
class RotationalKinematicTrajectory(Trajectory):
    alpha_continuous: bool

    def __init__(
        self,
        name: str,
        dim: int,
        alpha_continuous: bool = True,
        unit: str = "rad",
        vel_unit: str = "rad/s",
        acc_unit: str = "rad/s^2",
    ) -> None:
        if dim not in (1, 2, 3):
            raise ValueError(
                f"RotationalKinematicTrajectory: dim must be 1, 2, or 3, got {dim}"
            )
        super().__init__(
            name=name,
            dim=dim,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )
        self.alpha_continuous = alpha_continuous

    def orientation(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def omega(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def alpha(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def value(self, t: np.float64) -> np.ndarray:
        result = self.orientation(t)
        return result

    def deriv(self, t: np.float64) -> np.ndarray:
        result = self.omega(t)
        return result

    def deriv2(self, t: np.float64) -> np.ndarray:
        result = self.alpha(t)
        return result

    def describe(self) -> str:
        u = f", unit={self.unit}" if self.unit != "" else ""
        return f"{self.dim}D rotational kinematic trajectory ({self.name}{u})"


@beartype
class RotationalKinematicTrajectory1D(RotationalKinematicTrajectory):
    def __init__(
        self,
        name: str = "rot_1d",
        alpha_continuous: bool = True,
        unit: str = "rad",
        vel_unit: str = "rad/s",
        acc_unit: str = "rad/s^2",
    ) -> None:
        super().__init__(
            name=name,
            dim=1,
            alpha_continuous=alpha_continuous,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )


@beartype
class RotationalKinematicTrajectory2D(RotationalKinematicTrajectory):
    def __init__(
        self,
        name: str = "rot_2d",
        alpha_continuous: bool = True,
        unit: str = "rad",
        vel_unit: str = "rad/s",
        acc_unit: str = "rad/s^2",
    ) -> None:
        super().__init__(
            name=name,
            dim=2,
            alpha_continuous=alpha_continuous,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )


@beartype
class RotationalKinematicTrajectory3D(RotationalKinematicTrajectory):
    def __init__(
        self,
        name: str = "rot_3d",
        alpha_continuous: bool = True,
        unit: str = "1",
        vel_unit: str = "rad/s",
        acc_unit: str = "rad/s^2",
    ) -> None:
        super().__init__(
            name=name,
            dim=3,
            alpha_continuous=alpha_continuous,
            unit=unit,
            vel_unit=vel_unit,
            acc_unit=acc_unit,
        )

    def quat(self, t: np.float64) -> np.ndarray:
        _ = t
        raise NotImplementedError

    def orientation(self, t: np.float64) -> np.ndarray:
        result = self.quat(t)
        return result


@beartype
class TrackingReference:
    name: str
    position_refs: list[Trajectory]
    velocity_refs: list[Trajectory]
    trajectories: list[Trajectory]
    pos_index_map: list[tuple[int, int]]
    vel_index_map: list[tuple[int, int]]
    acc_index_map: list[tuple[int, int]]

    def __init__(
        self,
        trajectories: list[Trajectory] | None = None,
        position_refs: list[Trajectory] | None = None,
        velocity_refs: list[Trajectory] | None = None,
        name: str = "tracking_ref",
    ) -> None:
        self.name = name
        if position_refs is not None or velocity_refs is not None:
            self.position_refs = [] if position_refs is None else list(position_refs)
            self.velocity_refs = [] if velocity_refs is None else list(velocity_refs)
            self.trajectories = [*self.position_refs, *self.velocity_refs]
        else:
            self.trajectories = [] if trajectories is None else list(trajectories)
            self.position_refs = list(self.trajectories)
            self.velocity_refs = []
        self.pos_index_map = []
        self.vel_index_map = []
        self.acc_index_map = []
        self._rebuild_maps()

    def _rebuild_maps(self) -> None:
        self.pos_index_map = []
        self.vel_index_map = []
        self.acc_index_map = []
        for r_i, traj in enumerate(self.position_refs):
            for c_i in range(traj.dim):
                self.pos_index_map.append((r_i, c_i))
                self.vel_index_map.append((r_i, c_i))
                self.acc_index_map.append((r_i, c_i))
        n_pos = len(self.position_refs)
        for v_i, traj in enumerate(self.velocity_refs):
            r_i = n_pos + v_i
            for c_i in range(traj.dim):
                self.vel_index_map.append((r_i, c_i))
                self.acc_index_map.append((r_i, c_i))

    def add(self, traj: Trajectory, velocity_only: bool = False) -> None:
        if velocity_only:
            self.velocity_refs.append(traj)
        else:
            self.position_refs.append(traj)
        self.trajectories = [*self.position_refs, *self.velocity_refs]
        self._rebuild_maps()

    def pos(self, t: np.float64) -> np.ndarray:
        if len(self.position_refs) == 0:
            return np.zeros(0, dtype=np.float64)
        parts = [np.asarray(tr.value(t), dtype=np.float64).reshape(-1) for tr in self.position_refs]
        return np.concatenate(parts)

    def vel(self, t: np.float64) -> np.ndarray:
        if len(self.trajectories) == 0:
            return np.zeros(0, dtype=np.float64)
        parts = [np.asarray(tr.deriv(t), dtype=np.float64).reshape(-1) for tr in self.trajectories]
        return np.concatenate(parts)

    def acc(self, t: np.float64) -> np.ndarray:
        if len(self.trajectories) == 0:
            return np.zeros(0, dtype=np.float64)
        parts = [np.asarray(tr.deriv2(t), dtype=np.float64).reshape(-1) for tr in self.trajectories]
        return np.concatenate(parts)

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> Trajectory:
        return self.trajectories[idx]

    def __iter__(self):
        return iter(self.trajectories)
