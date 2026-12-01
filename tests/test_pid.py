import numpy as np

from drone.controllers.pid import CascadedPIDController
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.trajectories import CircleTrajectory, StepTrajectory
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


def test_pid_step_response_converges() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = CascadedPIDController(params)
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
    assert metrics.final_pos_error_m < 0.05


def test_pid_circle_tracking() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = CascadedPIDController(params)
    trajectory = CircleTrajectory(
        center_p_ned=np.array([0.0, 0.0, -3.0], dtype=np.float64),
        radius_m=1.5,
        angular_speed_radps=0.6,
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
    assert metrics.pos_rmse_m < 0.3
    assert metrics.final_pos_error_m < 0.2


def test_pid_reset_clears_integral_state() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = CascadedPIDController(params)
    trajectory = StepTrajectory(
        initial_p_ned=np.zeros(3, dtype=np.float64),
        target_p_ned=np.array([1.0, 1.0, -2.0], dtype=np.float64),
        step_time_s=0.2,
    )
    config = SimConfig(duration_s=3.0, dt_s=0.01)

    log1 = run_simulation(plant, controller, trajectory, _zero_state(), config)
    log2 = run_simulation(plant, controller, trajectory, _zero_state(), config)

    assert np.array_equal(log1.p_ned, log2.p_ned)
    assert np.array_equal(log1.thrust_n, log2.thrust_n)
