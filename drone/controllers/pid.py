from dataclasses import dataclass

import numpy as np

from drone.controllers.common import accel_to_thrust_and_euler, attitude_error_euler
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class PIDGains:
    kp_pos: Vec3
    ki_pos: Vec3
    kd_pos: Vec3
    kp_att: Vec3
    kd_att: Vec3
    max_tilt_rad: float = 0.6
    max_pos_integral: float = 0.5


def default_pid_gains() -> PIDGains:
    return PIDGains(
        kp_pos=np.array([4.0, 4.0, 6.0], dtype=np.float64),
        ki_pos=np.array([0.1, 0.1, 0.2], dtype=np.float64),
        kd_pos=np.array([3.2, 3.2, 4.2], dtype=np.float64),
        kp_att=np.array([2.5, 2.5, 1.5], dtype=np.float64),
        kd_att=np.array([0.45, 0.45, 0.4], dtype=np.float64),
    )


class CascadedPIDController:
    def __init__(self, params: DroneParams, gains: PIDGains | None = None) -> None:
        self.params = params
        self.gains = gains if gains is not None else default_pid_gains()
        self._pos_integral: Vec3 = np.zeros(3, dtype=np.float64)
        self._last_t_s: float | None = None

    def reset(self) -> None:
        self._pos_integral = np.zeros(3, dtype=np.float64)
        self._last_t_s = None

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        dt_s = 0.0 if self._last_t_s is None else max(0.0, t_s - self._last_t_s)
        self._last_t_s = t_s

        pos_err = ref.p_ned - state.p_ned
        vel_err = ref.v_ned - state.v_ned
        self._pos_integral = np.clip(
            self._pos_integral + pos_err * dt_s,
            -self.gains.max_pos_integral,
            self.gains.max_pos_integral,
        )

        a_cmd = (
            ref.a_ned
            + self.gains.kp_pos * pos_err
            + self.gains.ki_pos * self._pos_integral
            + self.gains.kd_pos * vel_err
        )
        thrust_n, euler_des = accel_to_thrust_and_euler(
            a_cmd, ref.yaw_rad, state, self.params, self.gains.max_tilt_rad
        )

        att_err = attitude_error_euler(euler_des, state)
        omega_des = np.array([0.0, 0.0, ref.yaw_rate_radps], dtype=np.float64)
        torque_body = self.gains.kp_att * att_err + self.gains.kd_att * (
            omega_des - state.omega_body
        )

        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)
