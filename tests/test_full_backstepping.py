import numpy as np

from drone.controllers.full_backstepping import FullBacksteppingController
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.so3 import euler_zyx_to_rotmat, exp_so3
from drone.trajectories import CircleTrajectory, HoverTrajectory, StepTrajectory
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


def test_full_backstepping_hover_equilibrium() -> None:
    params = _default_params()
    controller = FullBacksteppingController(params)
    target_p = np.array([1.0, -2.0, -3.0], dtype=np.float64)
    state = State(
        p_ned=target_p,
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )
    ref = Reference(
        p_ned=target_p,
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
    )
    ctrl = controller.compute(0.0, state, ref)
    assert np.isclose(ctrl.thrust_n, params.mass_kg * params.gravity_mps2, atol=1e-12)
    assert np.allclose(ctrl.torque_body, np.zeros(3, dtype=np.float64), atol=1e-12)


def test_full_backstepping_alpha3_dot_matches_finite_difference() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = FullBacksteppingController(params)
    trajectory = CircleTrajectory(
        center_p_ned=np.array([0.0, 0.0, -3.0], dtype=np.float64),
        radius_m=1.5,
        angular_speed_radps=1.6,
    )
    t_s = 0.7
    ref = trajectory.get_reference(t_s)
    state = State(
        p_ned=ref.p_ned + np.array([0.2, -0.15, 0.1], dtype=np.float64),
        v_ned=ref.v_ned + np.array([-0.3, 0.25, -0.15], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(0.18, -0.14, 0.22),
        omega_body=np.array([0.4, -0.3, 0.2], dtype=np.float64),
    )
    ctrl = controller.compute(t_s, state, ref)
    _, _, _, alpha3_dot, _ = controller._evaluate(state, ref)

    p_dot, v_dot, _, omega_dot = plant.state_derivatives(state, ctrl)
    eps = 1e-6

    state_plus = State(
        p_ned=state.p_ned + eps * p_dot,
        v_ned=state.v_ned + eps * v_dot,
        R_body_to_ned=state.R_body_to_ned @ exp_so3(eps * state.omega_body),
        omega_body=state.omega_body + eps * omega_dot,
    )
    state_minus = State(
        p_ned=state.p_ned - eps * p_dot,
        v_ned=state.v_ned - eps * v_dot,
        R_body_to_ned=state.R_body_to_ned @ exp_so3(-eps * state.omega_body),
        omega_body=state.omega_body - eps * omega_dot,
    )
    _, _, alpha3_plus, _, _ = controller._evaluate(
        state_plus, trajectory.get_reference(t_s + eps)
    )
    _, _, alpha3_minus, _, _ = controller._evaluate(
        state_minus, trajectory.get_reference(t_s - eps)
    )
    alpha3_dot_fd = (alpha3_plus - alpha3_minus) / (2.0 * eps)
    assert np.allclose(alpha3_dot, alpha3_dot_fd, atol=1e-4)


def test_full_backstepping_step_response_converges() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = FullBacksteppingController(params)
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


def test_full_backstepping_circle_tracking() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = FullBacksteppingController(params)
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
    assert metrics.pos_rmse_m < 0.05
    assert metrics.final_pos_error_m < 0.05


def test_full_backstepping_lyapunov_decays_6dof() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = FullBacksteppingController(params)
    target_p = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    trajectory = HoverTrajectory(target_p_ned=target_p)
    initial_state = State(
        p_ned=np.array([0.8, -0.6, -1.2], dtype=np.float64),
        v_ned=np.array([-0.2, 0.3, -0.1], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(0.25, -0.2, 0.3),
        omega_body=np.array([0.5, -0.4, 0.3], dtype=np.float64),
    )
    log = run_simulation(
        plant,
        controller,
        trajectory,
        initial_state,
        SimConfig(duration_s=6.0, dt_s=0.005),
    )

    ref = trajectory.get_reference(0.0)
    v4_vals = np.zeros(len(log.t_s), dtype=np.float64)
    for idx in range(len(log.t_s)):
        state_k = State(
            p_ned=log.p_ned[idx],
            v_ned=log.v_ned[idx],
            R_body_to_ned=log.R_body_to_ned[idx],
            omega_body=log.omega_body[idx],
        )
        v4_vals[idx] = controller.lyapunov_value(state_k, ref)

    assert np.all(np.diff(v4_vals) <= 1e-9)
    assert v4_vals[-1] < 1e-4 * v4_vals[0]
