from dataclasses import dataclass

import numpy as np

from drone.controllers.common import accel_to_thrust_and_euler, attitude_error_euler
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class SMCGains:
    lambda_pos: Vec3
    k_pos: Vec3
    lambda_att: Vec3
    k_att: Vec3
    phi_pos: float = 0.2
    phi_att: float = 0.2
    max_tilt_rad: float = 0.6


def default_smc_gains() -> SMCGains:
    return SMCGains(
        lambda_pos=np.array([2.5, 2.5, 2.5], dtype=np.float64),
        k_pos=np.array([2.5, 2.5, 2.5], dtype=np.float64),
        lambda_att=np.array([8.0, 8.0, 4.0], dtype=np.float64),
        k_att=np.array([15.0, 15.0, 8.0], dtype=np.float64),
    )


class SMCController:
    def __init__(
        self,
        params: DroneParams,
        gains: SMCGains | None = None,
    ) -> None:
        self.params = params
        self.gains = gains if gains is not None else default_smc_gains()

    def reset(self) -> None:
        pass

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        e_pos = ref.p_ned - state.p_ned
        e_vel = ref.v_ned - state.v_ned

        s_pos = e_vel + self.gains.lambda_pos * e_pos
        a_cmd = (
            ref.a_ned
            + self.gains.lambda_pos * e_vel
            + self.gains.k_pos * np.tanh(s_pos / self.gains.phi_pos)
        )

        thrust_n, euler_des = accel_to_thrust_and_euler(
            a_cmd, ref.yaw_rad, state, self.params, self.gains.max_tilt_rad
        )

        e_att = attitude_error_euler(euler_des, state)
        omega_des = np.array([0.0, 0.0, ref.yaw_rate_radps], dtype=np.float64)
        e_omega = omega_des - state.omega_body

        s_att = e_omega + self.gains.lambda_att * e_att
        omega_dot_cmd = self.gains.lambda_att * e_omega + self.gains.k_att * np.tanh(
            s_att / self.gains.phi_att
        )

        torque_body = self.params.inertia_body @ omega_dot_cmd + np.cross(
            state.omega_body,
            self.params.inertia_body @ state.omega_body,
        )

        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)
