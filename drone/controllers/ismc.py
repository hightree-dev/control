from dataclasses import dataclass

import numpy as np

from drone.controllers.common import accel_to_thrust_and_euler, attitude_error_euler
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class ISMCGains:
    lambda_pos: Vec3
    ki_pos: Vec3
    k_pos: Vec3
    lambda_att: Vec3
    ki_att: Vec3
    k_att: Vec3
    phi_pos: float = 0.6
    phi_att: float = 0.5
    max_pos_integral: float = 10.0
    max_att_integral: float = 5.0
    max_tilt_rad: float = 0.6


def default_ismc_gains() -> ISMCGains:
    return ISMCGains(
        lambda_pos=np.array([5.0, 5.0, 5.0], dtype=np.float64),
        ki_pos=np.array([6.25, 6.25, 6.25], dtype=np.float64),
        k_pos=np.array([3.5, 3.5, 3.5], dtype=np.float64),
        lambda_att=np.array([30.0, 30.0, 18.0], dtype=np.float64),
        ki_att=np.array([225.0, 225.0, 81.0], dtype=np.float64),
        k_att=np.array([8.0, 8.0, 4.0], dtype=np.float64),
    )


class ISMCController:
    def __init__(
        self,
        params: DroneParams,
        gains: ISMCGains | None = None,
    ) -> None:
        self.params = params
        self.gains = gains if gains is not None else default_ismc_gains()
        self._int_e_pos: Vec3 = np.zeros(3, dtype=np.float64)
        self._int_e_att: Vec3 = np.zeros(3, dtype=np.float64)
        self._s_pos_0: Vec3 | None = None
        self._s_att_0: Vec3 | None = None
        self._last_t_s: float | None = None
        self._last_s_pos: Vec3 = np.zeros(3, dtype=np.float64)
        self._last_s_att: Vec3 = np.zeros(3, dtype=np.float64)

    @property
    def last_s_pos(self) -> Vec3:
        return self._last_s_pos.copy()

    @property
    def last_s_att(self) -> Vec3:
        return self._last_s_att.copy()

    def reset(self) -> None:
        self._int_e_pos = np.zeros(3, dtype=np.float64)
        self._int_e_att = np.zeros(3, dtype=np.float64)
        self._s_pos_0 = None
        self._s_att_0 = None
        self._last_t_s = None
        self._last_s_pos = np.zeros(3, dtype=np.float64)
        self._last_s_att = np.zeros(3, dtype=np.float64)

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        dt_s = 0.0 if self._last_t_s is None else max(0.0, t_s - self._last_t_s)
        self._last_t_s = t_s

        e_pos = ref.p_ned - state.p_ned
        e_vel = ref.v_ned - state.v_ned

        self._int_e_pos = np.clip(
            self._int_e_pos + e_pos * dt_s,
            -self.gains.max_pos_integral,
            self.gains.max_pos_integral,
        )
        if self._s_pos_0 is None:
            self._s_pos_0 = e_vel + self.gains.lambda_pos * e_pos

        s_pos = (
            e_vel
            + self.gains.lambda_pos * e_pos
            + self.gains.ki_pos * self._int_e_pos
            - self._s_pos_0
        )
        self._last_s_pos = s_pos

        a_cmd = (
            ref.a_ned
            + self.gains.lambda_pos * e_vel
            + self.gains.ki_pos * e_pos
            + self.gains.k_pos * np.tanh(s_pos / self.gains.phi_pos)
        )

        thrust_n, euler_des = accel_to_thrust_and_euler(
            a_cmd, ref.yaw_rad, state, self.params, self.gains.max_tilt_rad
        )

        e_att = attitude_error_euler(euler_des, state)
        omega_des = np.array([0.0, 0.0, ref.yaw_rate_radps], dtype=np.float64)
        e_omega = omega_des - state.omega_body

        self._int_e_att = np.clip(
            self._int_e_att + e_att * dt_s,
            -self.gains.max_att_integral,
            self.gains.max_att_integral,
        )
        if self._s_att_0 is None:
            self._s_att_0 = e_omega + self.gains.lambda_att * e_att

        s_att = (
            e_omega
            + self.gains.lambda_att * e_att
            + self.gains.ki_att * self._int_e_att
            - self._s_att_0
        )
        self._last_s_att = s_att

        omega_dot_cmd = (
            self.gains.lambda_att * e_omega
            + self.gains.ki_att * e_att
            + self.gains.k_att * np.tanh(s_att / self.gains.phi_att)
        )

        torque_body = self.params.inertia_body @ omega_dot_cmd + np.cross(
            state.omega_body,
            self.params.inertia_body @ state.omega_body,
        )

        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)
