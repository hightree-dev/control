import numpy as np

from drone.controllers.backstepping import BacksteppingController
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.trajectories import CircleTrajectory, HoverTrajectory, StepTrajectory
from drone.types import DroneParams, State


def _default_params() -> DroneParams:
    return DroneParams(
        mass_kg=1.5,
        inertia_body=np.diag([0.02, 0.02, 0.04]).astype(np.float64),
        gravity_mps2=9.81,
    )


def _zero_state() -> State:
    return State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )


def test_backstepping_step_response_converges() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = BacksteppingController(params)
    trajectory = StepTrajectory(
        initial_p_ned=np.zeros(3, dtype=np.float64),
        target_p_ned=np.array([1.5, -1.0, -3.0], dtype=np.float64),
        step_time_s=0.5,
    )
    log = run_simulation(
        plant,
        controller,
        trajectory,
        _zero_state(),
        SimConfig(duration_s=8.0, dt_s=0.01),
    )
    metrics = compute_metrics(log)
    assert metrics.final_pos_error_m < 0.01


def test_backstepping_circle_tracking() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = BacksteppingController(params)
    trajectory = CircleTrajectory(
        center_p_ned=np.array([0.0, 0.0, -3.0], dtype=np.float64),
        radius_m=1.5,
        angular_speed_radps=1.6,
    )
    ref0 = trajectory.get_reference(0.0)
    initial_state = State(
        p_ned=ref0.p_ned,
        v_ned=ref0.v_ned,
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )
    log = run_simulation(
        plant,
        controller,
        trajectory,
        initial_state,
        SimConfig(duration_s=10.0, dt_s=0.01),
    )
    metrics = compute_metrics(log)
    assert metrics.pos_rmse_m < 0.15
    assert metrics.final_pos_error_m < 0.15


def test_backstepping_lyapunov_decays() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = BacksteppingController(params)
    target_p = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    trajectory = HoverTrajectory(target_p_ned=target_p)
    log = run_simulation(
        plant,
        controller,
        trajectory,
        _zero_state(),
        SimConfig(duration_s=5.0, dt_s=0.01),
    )

    k1 = controller.gains.k1_pos
    lyapunov_vals = np.zeros(len(log.t_s), dtype=np.float64)
    for idx in range(len(log.t_s)):
        z1 = target_p - log.p_ned[idx]
        z2 = k1 * z1 - log.v_ned[idx]
        lyapunov_vals[idx] = 0.5 * float(np.dot(z1, z1) + np.dot(z2, z2))

    assert np.all(np.diff(lyapunov_vals) <= 1e-12)
    assert lyapunov_vals[-1] < 1e-4 * lyapunov_vals[0]
