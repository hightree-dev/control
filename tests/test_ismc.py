import numpy as np

from drone.controllers.ismc import ISMCController, ISMCGains, default_ismc_gains
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.so3 import euler_zyx_to_rotmat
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


def test_ismc_reaching_phase_eliminated_at_initial_step() -> None:
    params = _default_params()
    base = default_ismc_gains()
    zero_switch_gains = ISMCGains(
        lambda_pos=base.lambda_pos,
        ki_pos=base.ki_pos,
        k_pos=np.zeros(3, dtype=np.float64),
        lambda_att=base.lambda_att,
        ki_att=base.ki_att,
        k_att=np.zeros(3, dtype=np.float64),
        phi_pos=base.phi_pos,
        phi_att=base.phi_att,
    )
    high_switch_gains = ISMCGains(
        lambda_pos=base.lambda_pos,
        ki_pos=base.ki_pos,
        k_pos=np.array([50.0, 50.0, 50.0], dtype=np.float64),
        lambda_att=base.lambda_att,
        ki_att=base.ki_att,
        k_att=np.array([50.0, 50.0, 50.0], dtype=np.float64),
        phi_pos=base.phi_pos,
        phi_att=base.phi_att,
    )

    ctrl_zero = ISMCController(params, gains=zero_switch_gains)
    ctrl_high = ISMCController(params, gains=high_switch_gains)

    state = State(
        p_ned=np.array([0.4, -0.7, -1.2], dtype=np.float64),
        v_ned=np.array([-0.5, 0.8, 0.3], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(0.15, -0.2, 0.35),
        omega_body=np.array([0.2, -0.3, 0.1], dtype=np.float64),
    )
    ref = Reference(
        p_ned=np.array([2.0, -1.5, -3.0], dtype=np.float64),
        v_ned=np.array([0.5, 0.2, -0.1], dtype=np.float64),
        a_ned=np.array([0.1, -0.2, 0.0], dtype=np.float64),
        yaw_rad=0.1,
        yaw_rate_radps=0.2,
    )

    u_zero = ctrl_zero.compute(0.0, state, ref)
    u_high = ctrl_high.compute(0.0, state, ref)

    assert np.allclose(ctrl_zero.last_s_pos, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(ctrl_zero.last_s_att, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(ctrl_high.last_s_pos, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(ctrl_high.last_s_att, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.isclose(u_zero.thrust_n, u_high.thrust_n, atol=1e-12)
    assert np.allclose(u_zero.torque_body, u_high.torque_body, atol=1e-12)


def test_ismc_reset_restores_initial_state() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = ISMCController(params)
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
    assert np.array_equal(log1.torque_body, log2.torque_body)

    controller.reset()
    ref_offset = Reference(
        p_ned=np.array([3.0, -2.0, -4.0], dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
    )
    controller.compute(0.0, _zero_state(), ref_offset)
    assert np.allclose(controller.last_s_pos, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(controller.last_s_att, np.zeros(3, dtype=np.float64), atol=1e-12)


def test_ismc_step_response_converges() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = ISMCController(params)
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
    assert np.all(np.isfinite(log.thrust_n))
    assert np.all(np.isfinite(log.torque_body))
    assert np.all(log.thrust_n >= 0.0)


def test_ismc_circle_tracking() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    controller = ISMCController(params)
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
    assert np.all(np.isfinite(log.thrust_n))
    assert np.all(np.isfinite(log.torque_body))
    assert np.all(log.thrust_n >= 0.0)


def test_ismc_finite_inputs_and_anti_windup() -> None:
    params = _default_params()
    base = default_ismc_gains()
    gains = ISMCGains(
        lambda_pos=base.lambda_pos,
        ki_pos=base.ki_pos,
        k_pos=base.k_pos,
        lambda_att=base.lambda_att,
        ki_att=base.ki_att,
        k_att=base.k_att,
        phi_pos=base.phi_pos,
        phi_att=base.phi_att,
        max_pos_integral=1.0,
        max_att_integral=0.5,
    )
    controller = ISMCController(params, gains=gains)
    large_state = State(
        p_ned=np.array([-20.0, 15.0, 10.0], dtype=np.float64),
        v_ned=np.array([5.0, -5.0, 2.0], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(0.5, -0.5, 2.5),
        omega_body=np.array([3.0, -2.5, 1.5], dtype=np.float64),
    )
    far_ref = Reference(
        p_ned=np.array([20.0, -15.0, -25.0], dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
        yaw_rad=-2.5,
    )

    for step_idx in range(200):
        ctrl = controller.compute(step_idx * 0.05, large_state, far_ref)
        assert np.isfinite(ctrl.thrust_n)
        assert ctrl.thrust_n >= 0.0
        assert np.all(np.isfinite(ctrl.torque_body))

    assert np.all(np.abs(controller._int_e_pos) <= gains.max_pos_integral + 1e-12)
    assert np.all(np.abs(controller._int_e_att) <= gains.max_att_integral + 1e-12)


def test_ismc_cancels_gyroscopic_torque() -> None:
    inertia = np.diag([0.015, 0.025, 0.04]).astype(np.float64)
    params = DroneParams(mass_kg=1.5, inertia_body=inertia, gravity_mps2=9.81)
    plant = QuadrotorPlant(params)
    gains = ISMCGains(
        lambda_pos=np.zeros(3, dtype=np.float64),
        ki_pos=np.zeros(3, dtype=np.float64),
        k_pos=np.zeros(3, dtype=np.float64),
        lambda_att=np.zeros(3, dtype=np.float64),
        ki_att=np.zeros(3, dtype=np.float64),
        k_att=np.zeros(3, dtype=np.float64),
    )
    controller = ISMCController(params, gains=gains)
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


def test_ismc_rejects_mass_mismatch_perturbation() -> None:
    nominal_params = _default_params()
    perturbed_params = DroneParams(
        mass_kg=nominal_params.mass_kg * 1.1,
        inertia_body=nominal_params.inertia_body,
        gravity_mps2=nominal_params.gravity_mps2,
    )
    plant = QuadrotorPlant(perturbed_params)
    controller = ISMCController(nominal_params)
    trajectory = HoverTrajectory(
        target_p_ned=np.array([0.0, 0.0, -2.0], dtype=np.float64)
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
