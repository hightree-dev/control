from dataclasses import dataclass

import numpy as np

from drone.plant import E3_NED
from drone.so3 import rotmat_to_euler_zyx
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


def _wrap_angle_rad(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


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
        att_err = np.array(
            [
                roll_des - float(euler[0]),
                pitch_des - float(euler[1]),
                _wrap_angle_rad(ref.yaw_rad - float(euler[2])),
            ],
            dtype=np.float64,
        )
        omega_des = np.array([0.0, 0.0, ref.yaw_rate_radps], dtype=np.float64)
        torque_body = self.gains.kp_att * att_err + self.gains.kd_att * (
            omega_des - state.omega_body
        )

        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)
