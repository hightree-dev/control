import numpy as np

from drone.controllers.smc import SMCController, SMCGains, default_smc_gains
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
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


def test_smc_step_response_converges() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = SMCController(params)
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


def test_smc_circle_tracking() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = SMCController(params)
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
    assert metrics.final_pos_error_m < 0.1


def test_smc_sliding_surface_lyapunov_decays() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = SMCController(params)
    target_p = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    trajectory = HoverTrajectory(target_p_ned=target_p)
    log = run_simulation(
        plant,
        controller,
        trajectory,
        _zero_state(),
        SimConfig(duration_s=5.0, dt_s=0.01),
    )

    lambda_pos = controller.gains.lambda_pos
    lyapunov_vals = np.zeros(len(log.t_s), dtype=np.float64)
    for idx in range(len(log.t_s)):
        e_pos = target_p - log.p_ned[idx]
        e_vel = -log.v_ned[idx]
        s_pos = e_vel + lambda_pos * e_pos
        lyapunov_vals[idx] = 0.5 * float(np.dot(s_pos, s_pos))

    assert np.all(np.diff(lyapunov_vals) <= 1e-12)
    assert lyapunov_vals[-1] < 1e-6 * lyapunov_vals[0]


def test_smc_boundary_layer_smooths_switching() -> None:
    params = _default_params()
    base = default_smc_gains()
    narrow = SMCGains(
        lambda_pos=base.lambda_pos,
        k_pos=base.k_pos,
        lambda_att=base.lambda_att,
        k_att=base.k_att,
        phi_pos=0.1,
        phi_att=0.1,
    )
    wide = SMCGains(
        lambda_pos=base.lambda_pos,
        k_pos=base.k_pos,
        lambda_att=base.lambda_att,
        k_att=base.k_att,
        phi_pos=1.0,
        phi_att=1.0,
    )
    ctrl_narrow = SMCController(params, gains=narrow)
    ctrl_wide = SMCController(params, gains=wide)

    hover_ref = Reference(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
    )
    hover_ctrl = ctrl_narrow.compute(0.0, _zero_state(), hover_ref)
    hover_thrust = params.mass_kg * params.gravity_mps2
    assert np.isclose(hover_ctrl.thrust_n, hover_thrust, atol=1e-12)
    assert np.allclose(
        hover_ctrl.torque_body, np.zeros(3, dtype=np.float64), atol=1e-12
    )

    pos_ref = Reference(
        p_ned=np.array([0.0, 0.0, -0.05], dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
    )
    u_pos_narrow = ctrl_narrow.compute(0.0, _zero_state(), pos_ref)
    u_pos_wide = ctrl_wide.compute(0.0, _zero_state(), pos_ref)
    assert u_pos_narrow.thrust_n > u_pos_wide.thrust_n > hover_thrust

    att_state = State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.array([0.05, 0.0, 0.0], dtype=np.float64),
    )
    u_att_narrow = ctrl_narrow.compute(0.0, att_state, hover_ref)
    u_att_wide = ctrl_wide.compute(0.0, att_state, hover_ref)
    assert abs(float(u_att_narrow.torque_body[0])) > abs(
        float(u_att_wide.torque_body[0])
    )
    assert float(u_att_narrow.torque_body[0]) < 0.0
    assert float(u_att_wide.torque_body[0]) < 0.0


def test_smc_cancels_gyroscopic_torque() -> None:
    inertia = np.diag([0.015, 0.025, 0.04]).astype(np.float64)
    params = DroneParams(mass_kg=1.5, inertia_body=inertia, gravity_mps2=9.81)
    plant = QuadrotorPlant(params)
    gains = SMCGains(
        lambda_pos=np.zeros(3, dtype=np.float64),
        k_pos=np.zeros(3, dtype=np.float64),
        lambda_att=np.zeros(3, dtype=np.float64),
        k_att=np.zeros(3, dtype=np.float64),
    )
    controller = SMCController(params, gains=gains)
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
