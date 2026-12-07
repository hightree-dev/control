from dataclasses import dataclass

import numpy as np

from drone.controllers.common import wrap_angle_rad
from drone.plant import E3_NED
from drone.so3 import rotmat_to_euler_zyx
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class FullBacksteppingGains:
    k1_pos: Vec3
    k2_pos: Vec3
    k_b: float
    k3_att: float
    k_psi: float
    k4_omega: Vec3
    min_force_norm_n: float = 1e-6
    min_cos_angle: float = 1e-3


def default_full_backstepping_gains() -> FullBacksteppingGains:
    return FullBacksteppingGains(
        k1_pos=np.array([2.0, 2.0, 2.0], dtype=np.float64),
        k2_pos=np.array([2.5, 2.5, 2.5], dtype=np.float64),
        k_b=2.0,
        k3_att=8.0,
        k_psi=5.0,
        k4_omega=np.array([0.3, 0.3, 0.3], dtype=np.float64),
    )


class FullBacksteppingController:
    def __init__(
        self,
        params: DroneParams,
        gains: FullBacksteppingGains | None = None,
    ) -> None:
        self.params = params
        self.gains = gains if gains is not None else default_full_backstepping_gains()

    def reset(self) -> None:
        pass

    def _safe_cos(self, angle_rad: float) -> float:
        cos_val = float(np.cos(angle_rad))
        if abs(cos_val) < self.gains.min_cos_angle:
            return (
                self.gains.min_cos_angle
                if cos_val >= 0.0
                else -self.gains.min_cos_angle
            )
        return cos_val

    def _evaluate(
        self,
        state: State,
        ref: Reference,
    ) -> tuple[float, Vec3, Vec3, Vec3, float]:
        m = self.params.mass_kg
        g = self.params.gravity_mps2
        inertia = self.params.inertia_body
        k1 = self.gains.k1_pos
        k2 = self.gains.k2_pos
        k_b = self.gains.k_b
        k3 = self.gains.k3_att
        k_psi = self.gains.k_psi
        k4 = self.gains.k4_omega

        rot = state.R_body_to_ned
        r_t = rot.T
        omega = state.omega_body

        z1 = state.p_ned - ref.p_ned
        alpha1 = ref.v_ned - k1 * z1
        z2 = state.v_ned - alpha1
        z1_dot = z2 - k1 * z1

        alpha1_dot = ref.a_ned - k1 * z1_dot
        f_d = m * (g * E3_NED - alpha1_dot + z1 + k2 * z2)
        f_d_norm = max(float(np.linalg.norm(f_d)), self.gains.min_force_norm_n)
        b3_d = f_d / f_d_norm
        b3 = rot @ E3_NED
        thrust_raw = float(np.dot(f_d, b3))
        z2_dot = g * E3_NED - (thrust_raw / m) * b3 - alpha1_dot
        e_b = np.cross(E3_NED, r_t @ b3_d)

        z1_ddot = z2_dot - k1 * z1_dot
        alpha1_ddot = ref.j_ned - k1 * z1_ddot
        f_d_dot = m * (-alpha1_ddot + z1_dot + k2 * z2_dot)

        b3_dot = rot @ np.cross(omega, E3_NED)
        thrust_dot = float(np.dot(f_d_dot, b3) + np.dot(f_d, b3_dot))
        v_ddot = -(thrust_dot / m) * b3 - (thrust_raw / m) * b3_dot
        z2_ddot = v_ddot - alpha1_ddot
        alpha1_dddot = ref.s_ned - k1 * (z2_ddot - k1 * z1_ddot)
        f_d_ddot = m * (-alpha1_dddot + z1_ddot + k2 * z2_ddot)

        f_d_norm_dot = float(np.dot(b3_d, f_d_dot))
        b3_d_dot = (f_d_dot - f_d_norm_dot * b3_d) / f_d_norm
        omega_3d_ned = np.cross(b3_d, f_d_dot) / f_d_norm
        omega_3d_dot_ned = (
            np.cross(b3_d, f_d_ddot) / f_d_norm
            - 2.0 * (f_d_norm_dot / f_d_norm) * omega_3d_ned
        )

        omega_3d_body = r_t @ omega_3d_ned
        z2_body = r_t @ z2
        e3_cross_z2_body = np.cross(E3_NED, z2_body)
        alpha3_xy_vec = (
            omega_3d_body + (f_d_norm / (m * k_b)) * e3_cross_z2_body + k3 * e_b
        )

        euler = rotmat_to_euler_zyx(rot)
        phi = float(euler[0])
        theta = float(euler[1])
        psi = float(euler[2])
        e_psi = wrap_angle_rad(psi - ref.yaw_rad)

        c_phi = self._safe_cos(phi)
        s_phi = float(np.sin(phi))
        c_theta = self._safe_cos(theta)
        s_theta = float(np.sin(theta))
        tan_phi = s_phi / c_phi
        tan_theta = s_theta / c_theta

        yaw_term = ref.yaw_rate_radps - k_psi * e_psi
        alpha3_z = (c_theta / c_phi) * yaw_term - tan_phi * float(alpha3_xy_vec[1])
        alpha3_body = np.array(
            [float(alpha3_xy_vec[0]), float(alpha3_xy_vec[1]), alpha3_z],
            dtype=np.float64,
        )

        e_b_dot = np.cross(E3_NED, r_t @ b3_d_dot - np.cross(omega, r_t @ b3_d))
        omega_3d_body_dot = r_t @ omega_3d_dot_ned - np.cross(omega, omega_3d_body)
        z2_body_dot = r_t @ z2_dot - np.cross(omega, z2_body)
        alpha3_xy_dot_vec = (
            omega_3d_body_dot
            + (f_d_norm_dot / (m * k_b)) * e3_cross_z2_body
            + (f_d_norm / (m * k_b)) * np.cross(E3_NED, z2_body_dot)
            + k3 * e_b_dot
        )

        phi_dot = (
            float(omega[0])
            + s_phi * tan_theta * float(omega[1])
            + c_phi * tan_theta * float(omega[2])
        )
        theta_dot = c_phi * float(omega[1]) - s_phi * float(omega[2])
        psi_dot = (s_phi / c_theta) * float(omega[1]) + (c_phi / c_theta) * float(
            omega[2]
        )

        yaw_term_dot = ref.yaw_accel_radps2 - k_psi * (psi_dot - ref.yaw_rate_radps)
        c_ratio_dot = (-s_theta * c_phi * theta_dot + c_theta * s_phi * phi_dot) / (
            c_phi**2
        )
        alpha3_z_dot = (
            c_ratio_dot * yaw_term
            + (c_theta / c_phi) * yaw_term_dot
            - (phi_dot / (c_phi**2)) * float(alpha3_xy_vec[1])
            - tan_phi * float(alpha3_xy_dot_vec[1])
        )
        alpha3_dot_body = np.array(
            [float(alpha3_xy_dot_vec[0]), float(alpha3_xy_dot_vec[1]), alpha3_z_dot],
            dtype=np.float64,
        )

        z4 = omega - alpha3_body
        g_psi = np.array([0.0, s_phi / c_theta, c_phi / c_theta], dtype=np.float64)
        gyro = np.cross(omega, inertia @ omega)
        torque_body = (
            gyro + inertia @ alpha3_dot_body + k_b * e_b - e_psi * g_psi - k4 * z4
        )
        thrust_n = max(0.0, thrust_raw)

        lyapunov_v4 = (
            0.5 * float(np.dot(z1, z1))
            + 0.5 * float(np.dot(z2, z2))
            + k_b * (1.0 - float(np.dot(b3_d, b3)))
            + 0.5 * (e_psi**2)
            + 0.5 * float(z4 @ (inertia @ z4))
        )

        return thrust_n, torque_body, alpha3_body, alpha3_dot_body, lyapunov_v4

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        thrust_n, torque_body, _, _, _ = self._evaluate(state, ref)
        return ControlInput(thrust_n=thrust_n, torque_body=torque_body)

    def lyapunov_value(self, state: State, ref: Reference) -> float:
        _, _, _, _, lyapunov_v4 = self._evaluate(state, ref)
        return lyapunov_v4
