import numpy as np

from drone.controllers.fbl import FBLGains, FeedbackLinearizationController
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.trajectories import CircleTrajectory, StepTrajectory
from drone.types import DroneParams, Reference, State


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


def test_fbl_step_response_converges() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = FeedbackLinearizationController(params)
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


def test_fbl_circle_tracking() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = FeedbackLinearizationController(params)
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


def test_fbl_cancels_gyroscopic_torque() -> None:
    inertia = np.diag([0.015, 0.025, 0.04]).astype(np.float64)
    params = DroneParams(mass_kg=1.5, inertia_body=inertia, gravity_mps2=9.81)
    plant = QuadrotorPlant(params)
    gains = FBLGains(
        kp_pos=np.zeros(3, dtype=np.float64),
        kd_pos=np.zeros(3, dtype=np.float64),
        kp_att=np.zeros(3, dtype=np.float64),
        kd_att=np.zeros(3, dtype=np.float64),
    )
    controller = FeedbackLinearizationController(params, gains=gains)
    state = State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.array([1.0, -0.5, 0.8], dtype=np.float64),
    )
    ref = Reference(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
    )

    ctrl = controller.compute(0.0, state, ref)
    _, _, _, omega_dot = plant.state_derivatives(state, ctrl)
    assert np.allclose(omega_dot, np.zeros(3, dtype=np.float64), atol=1e-12)
