import numpy as np
from numpy.typing import NDArray

from drone.so3 import exp_so3, hat, project_so3
from drone.types import ControlInput, DroneParams, Mat3, State, Vec3

E3_NED: Vec3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)


class QuadrotorPlant:
    def __init__(self, params: DroneParams) -> None:
        self.params = params
        self._inertia_inv: Mat3 = np.linalg.inv(params.inertia_body)

    def drift_accel(self, state: State) -> NDArray[np.float64]:
        v_dot_drift = self.params.gravity_mps2 * E3_NED
        gyro_torque = np.cross(
            state.omega_body,
            self.params.inertia_body @ state.omega_body,
        )
        omega_dot_drift = -self._inertia_inv @ gyro_torque
        return np.concatenate([v_dot_drift, omega_dot_drift]).astype(np.float64)

    def input_matrix(self, state: State) -> NDArray[np.float64]:
        g_mat = np.zeros((6, 4), dtype=np.float64)
        g_mat[:3, 0] = -(1.0 / self.params.mass_kg) * (state.R_body_to_ned @ E3_NED)
        g_mat[3:, 1:] = self._inertia_inv
        return g_mat

    def state_derivatives(
        self,
        state: State,
        control: ControlInput,
    ) -> tuple[Vec3, Vec3, Mat3, Vec3]:
        p_dot_ned = state.v_ned
        v_dot_ned = self.params.gravity_mps2 * E3_NED - (
            control.thrust_n / self.params.mass_kg
        ) * (state.R_body_to_ned @ E3_NED)
        r_dot = state.R_body_to_ned @ hat(state.omega_body)
        gyro_torque = np.cross(
            state.omega_body,
            self.params.inertia_body @ state.omega_body,
        )
        omega_dot_body = self._inertia_inv @ (control.torque_body - gyro_torque)
        return p_dot_ned, v_dot_ned, r_dot, omega_dot_body

    def _translational_omega_derivs(
        self,
        v_ned: Vec3,
        rot_body_to_ned: Mat3,
        omega_body: Vec3,
        control: ControlInput,
    ) -> tuple[Vec3, Vec3, Vec3]:
        p_dot = v_ned
        v_dot = self.params.gravity_mps2 * E3_NED - (
            control.thrust_n / self.params.mass_kg
        ) * (rot_body_to_ned @ E3_NED)
        gyro_torque = np.cross(
            omega_body,
            self.params.inertia_body @ omega_body,
        )
        omega_dot = self._inertia_inv @ (control.torque_body - gyro_torque)
        return p_dot, v_dot, omega_dot

    def step(self, state: State, control: ControlInput, dt_s: float) -> State:
        p0 = state.p_ned
        v0 = state.v_ned
        r0 = state.R_body_to_ned
        w0 = state.omega_body

        dp1, dv1, dw1 = self._translational_omega_derivs(v0, r0, w0, control)

        v2 = v0 + 0.5 * dt_s * dv1
        w2 = w0 + 0.5 * dt_s * dw1
        r2 = r0 @ exp_so3(0.5 * dt_s * w0)
        dp2, dv2, dw2 = self._translational_omega_derivs(v2, r2, w2, control)

        v3 = v0 + 0.5 * dt_s * dv2
        w3 = w0 + 0.5 * dt_s * dw2
        r3 = r0 @ exp_so3(0.5 * dt_s * w2)
        dp3, dv3, dw3 = self._translational_omega_derivs(v3, r3, w3, control)

        v4 = v0 + dt_s * dv3
        w4 = w0 + dt_s * dw3
        r4 = r0 @ exp_so3(dt_s * w3)
        dp4, dv4, dw4 = self._translational_omega_derivs(v4, r4, w4, control)

        p_next = p0 + (dt_s / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4)
        v_next = v0 + (dt_s / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
        w_next = w0 + (dt_s / 6.0) * (dw1 + 2.0 * dw2 + 2.0 * dw3 + dw4)
        w_avg = (w0 + 2.0 * w2 + 2.0 * w3 + w4) / 6.0
        r_next = project_so3(r0 @ exp_so3(dt_s * w_avg))

        return State(
            p_ned=p_next,
            v_ned=v_next,
            R_body_to_ned=r_next,
            omega_body=w_next,
        )
