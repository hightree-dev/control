import numpy as np

from drone.plant import E3_NED
from drone.so3 import rotmat_to_euler_zyx
from drone.types import DroneParams, State, Vec3


def wrap_angle_rad(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def accel_to_thrust_and_euler(
    a_cmd_ned: Vec3,
    yaw_des_rad: float,
    state: State,
    params: DroneParams,
    max_tilt_rad: float,
) -> tuple[float, Vec3]:
    f_ned = params.mass_kg * (params.gravity_mps2 * E3_NED - a_cmd_ned)

    body_down_ned = state.R_body_to_ned @ E3_NED
    thrust_n = max(0.0, float(np.dot(f_ned, body_down_ned)))

    c_yaw = float(np.cos(yaw_des_rad))
    s_yaw = float(np.sin(yaw_des_rad))
    fx_yaw = c_yaw * float(f_ned[0]) + s_yaw * float(f_ned[1])
    fy_yaw = -s_yaw * float(f_ned[0]) + c_yaw * float(f_ned[1])
    fz_yaw = max(1e-6, float(f_ned[2]))

    pitch_des = float(np.clip(np.arctan2(fx_yaw, fz_yaw), -max_tilt_rad, max_tilt_rad))
    roll_des = float(
        np.clip(
            np.arctan2(-fy_yaw, np.hypot(fx_yaw, fz_yaw)),
            -max_tilt_rad,
            max_tilt_rad,
        )
    )
    euler_des = np.array([roll_des, pitch_des, yaw_des_rad], dtype=np.float64)
    return thrust_n, euler_des


def attitude_error_euler(euler_des_rad: Vec3, state: State) -> Vec3:
    euler = rotmat_to_euler_zyx(state.R_body_to_ned)
    return np.array(
        [
            float(euler_des_rad[0] - euler[0]),
            float(euler_des_rad[1] - euler[1]),
            wrap_angle_rad(float(euler_des_rad[2] - euler[2])),
        ],
        dtype=np.float64,
    )
