from dataclasses import dataclass, replace

import numpy as np

from drone.controllers.common import accel_to_thrust_and_euler, attitude_error_euler
from drone.plant import E3_NED
from drone.types import ControlInput, DroneParams, Reference, State, Vec3


@dataclass(frozen=True)
class AdaptiveBacksteppingGains:
    k1_pos: Vec3
    k2_pos: Vec3
    k3_att: Vec3
    k4_att: Vec3
    max_tilt_rad: float = 0.6
    gamma_mass: float = 0.05
    mass_init_kg: float | None = None
    mass_min_kg: float = 0.2
    mass_max_kg: float = 5.0


def default_adaptive_backstepping_gains(
    mass_init_kg: float | None = None,
) -> AdaptiveBacksteppingGains:
    return AdaptiveBacksteppingGains(
        k1_pos=np.array([2.5, 2.5, 2.5], dtype=np.float64),
        k2_pos=np.array([3.0, 3.0, 3.0], dtype=np.float64),
        k3_att=np.array([12.0, 12.0, 12.0], dtype=np.float64),
        k4_att=np.array([15.0, 15.0, 15.0], dtype=np.float64),
        mass_init_kg=mass_init_kg,
    )


class AdaptiveBacksteppingController:
    def __init__(
        self,
        params: DroneParams,
        gains: AdaptiveBacksteppingGains | None = None,
    ) -> None:
        self.params = params
        self.gains = (
            gains if gains is not None else default_adaptive_backstepping_gains()
        )
        self.m_hat: float = 0.0
        self._prev_t_s: float | None = None
        self.reset()

    def reset(self) -> None:
        init_mass_kg = (
            self.params.mass_kg
            if self.gains.mass_init_kg is None
            else self.gains.mass_init_kg
        )
        self.m_hat = float(
            np.clip(init_mass_kg, self.gains.mass_min_kg, self.gains.mass_max_kg)
        )
        self._prev_t_s = None

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        dt_s = 0.0 if self._prev_t_s is None else max(0.0, t_s - self._prev_t_s)
        self._prev_t_s = t_s

        z1 = ref.p_ned - state.p_ned
        v_virt = ref.v_ned + self.gains.k1_pos * z1
        z2 = v_virt - state.v_ned
        z1_dot = -self.gains.k1_pos * z1 + z2
        a_cmd = ref.a_ned + z1 + self.gains.k1_pos * z1_dot + self.gains.k2_pos * z2

        specific_force_ned = self.params.gravity_mps2 * E3_NED - a_cmd
        m_dot = -self.gains.gamma_mass * float(np.dot(z2, specific_force_ned))
        if (self.m_hat <= self.gains.mass_min_kg and m_dot < 0.0) or (
            self.m_hat >= self.gains.mass_max_kg and m_dot > 0.0
        ):
            m_dot = 0.0
        self.m_hat = float(
            np.clip(
                self.m_hat + dt_s * m_dot,
                self.gains.mass_min_kg,
                self.gains.mass_max_kg,
            )
        )

        adapted_params = replace(self.params, mass_kg=self.m_hat)
        thrust_n, euler_des = accel_to_thrust_and_euler(
            a_cmd, ref.yaw_rad, state, adapted_params, self.gains.max_tilt_rad
        )

        z3 = attitude_error_euler(euler_des, state)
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
