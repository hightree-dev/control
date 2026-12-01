from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from drone.plant import QuadrotorPlant
from drone.trajectories import Trajectory
from drone.types import ControlInput, Reference, State


class Controller(Protocol):
    def reset(self) -> None: ...

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput: ...


@dataclass(frozen=True)
class SimConfig:
    duration_s: float
    dt_s: float = 0.01


@dataclass(frozen=True)
class SimLog:
    t_s: NDArray[np.float64]
    p_ned: NDArray[np.float64]
    v_ned: NDArray[np.float64]
    R_body_to_ned: NDArray[np.float64]
    omega_body: NDArray[np.float64]
    ref_p_ned: NDArray[np.float64]
    thrust_n: NDArray[np.float64]
    torque_body: NDArray[np.float64]


@dataclass(frozen=True)
class SimMetrics:
    pos_rmse_m: float
    max_pos_error_m: float
    final_pos_error_m: float
    control_effort: float


def run_simulation(
    plant: QuadrotorPlant,
    controller: Controller,
    trajectory: Trajectory,
    initial_state: State,
    config: SimConfig,
) -> SimLog:
    n_steps = round(config.duration_s / config.dt_s)
    t_s = np.zeros(n_steps, dtype=np.float64)
    p_ned = np.zeros((n_steps, 3), dtype=np.float64)
    v_ned = np.zeros((n_steps, 3), dtype=np.float64)
    r_body_to_ned = np.zeros((n_steps, 3, 3), dtype=np.float64)
    omega_body = np.zeros((n_steps, 3), dtype=np.float64)
    ref_p_ned = np.zeros((n_steps, 3), dtype=np.float64)
    thrust_n = np.zeros(n_steps, dtype=np.float64)
    torque_body = np.zeros((n_steps, 3), dtype=np.float64)

    controller.reset()
    state = initial_state

    for idx in range(n_steps):
        current_t = idx * config.dt_s
        ref = trajectory.get_reference(current_t)
        ctrl = controller.compute(current_t, state, ref)

        t_s[idx] = current_t
        p_ned[idx] = state.p_ned
        v_ned[idx] = state.v_ned
        r_body_to_ned[idx] = state.R_body_to_ned
        omega_body[idx] = state.omega_body
        ref_p_ned[idx] = ref.p_ned
        thrust_n[idx] = ctrl.thrust_n
        torque_body[idx] = ctrl.torque_body

        state = plant.step(state, ctrl, config.dt_s)

    return SimLog(
        t_s=t_s,
        p_ned=p_ned,
        v_ned=v_ned,
        R_body_to_ned=r_body_to_ned,
        omega_body=omega_body,
        ref_p_ned=ref_p_ned,
        thrust_n=thrust_n,
        torque_body=torque_body,
    )


def compute_metrics(log: SimLog) -> SimMetrics:
    pos_errors = np.linalg.norm(log.p_ned - log.ref_p_ned, axis=1)
    pos_rmse_m = float(np.sqrt(np.mean(pos_errors**2)))
    max_pos_error_m = float(np.max(pos_errors))
    final_pos_error_m = float(pos_errors[-1])

    dt_s = float(log.t_s[1] - log.t_s[0]) if len(log.t_s) > 1 else 0.0
    torque_sq = np.sum(log.torque_body**2, axis=1)
    control_effort = float(np.sum(log.thrust_n**2 + torque_sq) * dt_s)

    return SimMetrics(
        pos_rmse_m=pos_rmse_m,
        max_pos_error_m=max_pos_error_m,
        final_pos_error_m=final_pos_error_m,
        control_effort=control_effort,
    )
