from dataclasses import dataclass

import numpy as np

from drone.controllers.common import accel_to_thrust_and_euler, attitude_error_euler
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class FBLGains:
    kp_pos: Vec3
    kd_pos: Vec3
    kp_att: Vec3
    kd_att: Vec3
    max_tilt_rad: float = 0.6


def default_fbl_gains() -> FBLGains:
    return FBLGains(
        kp_pos=np.array([9.0, 9.0, 9.0], dtype=np.float64),
        kd_pos=np.array([5.4, 5.4, 5.4], dtype=np.float64),
        kp_att=np.array([225.0, 225.0, 225.0], dtype=np.float64),
        kd_att=np.array([30.0, 30.0, 30.0], dtype=np.float64),
    )


class FeedbackLinearizationController:
    def __init__(self, params: DroneParams, gains: FBLGains | None = None) -> None:
        self.params = params
        self.gains = gains if gains is not None else default_fbl_gains()

    def reset(self) -> None:
        pass

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        pos_err = ref.p_ned - state.p_ned
        vel_err = ref.v_ned - state.v_ned

        a_cmd = ref.a_ned + self.gains.kp_pos * pos_err + self.gains.kd_pos * vel_err
        thrust_n, euler_des = accel_to_thrust_and_euler(
            a_cmd, ref.yaw_rad, state, self.params, self.gains.max_tilt_rad
        )

        att_err = attitude_error_euler(euler_des, state)
        omega_des = np.array([0.0, 0.0, ref.yaw_rate_radps], dtype=np.float64)
        v_omega = self.gains.kp_att * att_err + self.gains.kd_att * (
            omega_des - state.omega_body
        )

        torque_body = self.params.inertia_body @ v_omega + np.cross(
            state.omega_body, self.params.inertia_body @ state.omega_body
        )

        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)
