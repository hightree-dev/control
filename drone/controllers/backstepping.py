from dataclasses import dataclass

import numpy as np

from drone.plant import E3_NED
from drone.so3 import rotmat_to_euler_zyx
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class BacksteppingGains:
    k1_pos: Vec3
    k2_pos: Vec3
    k3_att: Vec3
    k4_att: Vec3
    max_tilt_rad: float = 0.6


def default_backstepping_gains() -> BacksteppingGains:
    return BacksteppingGains(
        k1_pos=np.array([2.5, 2.5, 2.5], dtype=np.float64),
        k2_pos=np.array([3.0, 3.0, 3.0], dtype=np.float64),
        k3_att=np.array([12.0, 12.0, 12.0], dtype=np.float64),
        k4_att=np.array([15.0, 15.0, 15.0], dtype=np.float64),
    )


def _wrap_angle_rad(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


class BacksteppingController:
    def __init__(
        self,
        params: DroneParams,
        gains: BacksteppingGains | None = None,
    ) -> None:
        self.params = params
        self.gains = gains if gains is not None else default_backstepping_gains()

    def reset(self) -> None:
        pass

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        z1 = ref.p_ned - state.p_ned
        v_virt = ref.v_ned + self.gains.k1_pos * z1
        z2 = v_virt - state.v_ned
        z1_dot = -self.gains.k1_pos * z1 + z2
        a_cmd = ref.a_ned + z1 + self.gains.k1_pos * z1_dot + self.gains.k2_pos * z2
        f_ned = self.params.mass_kg * (self.params.gravity_mps2 * E3_NED - a_cmd)

        body_down_ned = state.R_body_to_ned @ E3_NED
        thrust_n = max(0.0, float(np.dot(f_ned, body_down_ned)))

        c_yaw = float(np.cos(ref.yaw_rad))
        s_yaw = float(np.sin(ref.yaw_rad))
        fx_yaw = c_yaw * float(f_ned[0]) + s_yaw * float(f_ned[1])
        fy_yaw = -s_yaw * float(f_ned[0]) + c_yaw * float(f_ned[1])
        fz_yaw = max(1e-6, float(f_ned[2]))

        pitch_des = float(
            np.clip(
                np.arctan2(fx_yaw, fz_yaw),
                -self.gains.max_tilt_rad,
                self.gains.max_tilt_rad,
            )
        )
        roll_des = float(
            np.clip(
                np.arctan2(-fy_yaw, np.hypot(fx_yaw, fz_yaw)),
                -self.gains.max_tilt_rad,
                self.gains.max_tilt_rad,
            )
        )

        euler = rotmat_to_euler_zyx(state.R_body_to_ned)
        z3 = np.array(
            [
                roll_des - float(euler[0]),
                pitch_des - float(euler[1]),
                _wrap_angle_rad(ref.yaw_rad - float(euler[2])),
            ],
            dtype=np.float64,
        )
        omega_ref = np.array([0.0, 0.0, ref.yaw_rate_radps], dtype=np.float64)
        omega_virt = omega_ref + self.gains.k3_att * z3
        z4 = omega_virt - state.omega_body
        z3_dot = -self.gains.k3_att * z3 + z4
        omega_dot_cmd = z3 + self.gains.k3_att * z3_dot + self.gains.k4_att * z4

        torque_body = self.params.inertia_body @ omega_dot_cmd + np.cross(
            state.omega_body,
            self.params.inertia_body @ state.omega_body,
        )

        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)
