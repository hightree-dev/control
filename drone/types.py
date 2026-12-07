from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Vec3 = NDArray[np.float64]
Mat3 = NDArray[np.float64]


def _zero_vec3() -> Vec3:
    return np.zeros(3, dtype=np.float64)


@dataclass(frozen=True)
class DroneParams:
    mass_kg: float
    inertia_body: Mat3
    gravity_mps2: float = 9.81


@dataclass(frozen=True)
class State:
    p_ned: Vec3
    v_ned: Vec3
    R_body_to_ned: Mat3
    omega_body: Vec3


@dataclass(frozen=True)
class ControlInput:
    thrust_n: float
    torque_body: Vec3


@dataclass(frozen=True)
class Reference:
    p_ned: Vec3
    v_ned: Vec3
    a_ned: Vec3
    yaw_rad: float = 0.0
    yaw_rate_radps: float = 0.0
    j_ned: Vec3 = field(default_factory=_zero_vec3)
    s_ned: Vec3 = field(default_factory=_zero_vec3)
    yaw_accel_radps2: float = 0.0
