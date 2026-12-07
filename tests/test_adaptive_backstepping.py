import numpy as np

from drone.controllers import (
    AdaptiveBacksteppingController,
    AdaptiveBacksteppingGains,
    default_adaptive_backstepping_gains,
)
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.so3 import euler_zyx_to_rotmat
from drone.trajectories import CircleTrajectory, HoverTrajectory, StepTrajectory
from drone.types import DroneParams, Reference, State


def _make_params(mass_kg: float) -> DroneParams:
    return DroneParams(
        mass_kg=mass_kg,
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


def test_adaptive_backstepping_hover_mass_mismatch_converges() -> None:
    true_mass_kg = 1.5
    init_mass_kg = 1.0
    plant = QuadrotorPlant(_make_params(true_mass_kg))
    controller = AdaptiveBacksteppingController(
        _make_params(init_mass_kg),
        gains=default_adaptive_backstepping_gains(mass_init_kg=init_mass_kg),
    )
    trajectory = HoverTrajectory(
        target_p_ned=np.array([0.0, 0.0, -2.0], dtype=np.float64)
    )
    log = run_simulation(
        plant,
        controller,
        trajectory,
        _zero_state(),
        SimConfig(duration_s=10.0, dt_s=0.01),
    )
    metrics = compute_metrics(log)
    assert metrics.final_pos_error_m < 0.01
    assert abs(controller.m_hat - true_mass_kg) < 0.01


def test_adaptive_backstepping_step_heavy_mismatch_converges() -> None:
    nominal_mass_kg = 1.5
    true_mass_kg = 1.5 * nominal_mass_kg
    plant = QuadrotorPlant(_make_params(true_mass_kg))
    controller = AdaptiveBacksteppingController(_make_params(nominal_mass_kg))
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
        SimConfig(duration_s=10.0, dt_s=0.01),
    )
    metrics = compute_metrics(log)
    assert metrics.final_pos_error_m < 0.05
    assert abs(controller.m_hat - true_mass_kg) < 0.05


def test_adaptive_backstepping_circle_mass_mismatch_tracking() -> None:
    true_mass_kg = 1.5
    init_mass_kg = 1.0
    plant = QuadrotorPlant(_make_params(true_mass_kg))
    controller = AdaptiveBacksteppingController(
        _make_params(init_mass_kg),
        gains=default_adaptive_backstepping_gains(mass_init_kg=init_mass_kg),
    )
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
    assert abs(controller.m_hat - true_mass_kg) < 0.05


def test_adaptive_backstepping_lyapunov_decays_with_mass_mismatch() -> None:
    true_mass_kg = 1.5
    init_mass_kg = 1.0
    plant = QuadrotorPlant(_make_params(true_mass_kg))
    gains = default_adaptive_backstepping_gains(mass_init_kg=init_mass_kg)
    controller = AdaptiveBacksteppingController(_make_params(init_mass_kg), gains=gains)
    target_p = np.array([0.0, 0.0, -2.0], dtype=np.float64)
    trajectory = HoverTrajectory(target_p_ned=target_p)
    state = _zero_state()
    dt_s = 0.005
    n_steps = 2000
    lyapunov_vals = np.zeros(n_steps, dtype=np.float64)

    for idx in range(n_steps):
        t_s = idx * dt_s
        ref = trajectory.get_reference(t_s)
        z1 = ref.p_ned - state.p_ned
        z2 = gains.k1_pos * z1 - state.v_ned
        m_tilde = true_mass_kg - controller.m_hat
        lyapunov_vals[idx] = (
            0.5 * true_mass_kg * float(np.dot(z1, z1) + np.dot(z2, z2))
            + 0.5 * (m_tilde**2) / gains.gamma_mass
        )
        ctrl = controller.compute(t_s, state, ref)
        state = plant.step(state, ctrl, dt_s)

    assert np.all(np.diff(lyapunov_vals) <= 1e-9)
    assert lyapunov_vals[-1] < 1e-4 * lyapunov_vals[0]


def test_adaptive_backstepping_projection_bounds_under_extremes() -> None:
    params = _make_params(1.5)
    base = default_adaptive_backstepping_gains()

    low_gains = AdaptiveBacksteppingGains(
        k1_pos=base.k1_pos,
        k2_pos=base.k2_pos,
        k3_att=base.k3_att,
        k4_att=base.k4_att,
        gamma_mass=1.0,
        mass_init_kg=0.01,
        mass_min_kg=0.2,
        mass_max_kg=5.0,
    )
    low_ctrl = AdaptiveBacksteppingController(params, gains=low_gains)
    assert low_gains.mass_min_kg <= low_ctrl.m_hat <= low_gains.mass_max_kg

    high_gains = AdaptiveBacksteppingGains(
        k1_pos=base.k1_pos,
        k2_pos=base.k2_pos,
        k3_att=base.k3_att,
        k4_att=base.k4_att,
        gamma_mass=1.0,
        mass_init_kg=25.0,
        mass_min_kg=0.2,
        mass_max_kg=5.0,
    )
    high_ctrl = AdaptiveBacksteppingController(params, gains=high_gains)
    assert high_gains.mass_min_kg <= high_ctrl.m_hat <= high_gains.mass_max_kg

    push_down_state = State(
        p_ned=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        v_ned=np.array([0.0, 0.0, -2.0], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(0.4, -0.4, 1.0),
        omega_body=np.array([2.0, -2.0, 1.0], dtype=np.float64),
    )
    push_down_ref = Reference(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.array([0.0, 0.0, -25.0], dtype=np.float64),
    )
    push_up_state = State(
        p_ned=np.array([0.0, 0.0, 50.0], dtype=np.float64),
        v_ned=np.array([0.0, 0.0, 20.0], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(-0.4, 0.4, -1.0),
        omega_body=np.array([-2.0, 2.0, -1.0], dtype=np.float64),
    )
    origin_ref = Reference(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        a_ned=np.zeros(3, dtype=np.float64),
    )

    for step_idx in range(100):
        t_s = step_idx * 0.05
        ctrl_low = low_ctrl.compute(t_s, push_down_state, push_down_ref)
        ctrl_high = high_ctrl.compute(t_s, push_up_state, origin_ref)
        assert low_gains.mass_min_kg <= low_ctrl.m_hat <= low_gains.mass_max_kg
        assert high_gains.mass_min_kg <= high_ctrl.m_hat <= high_gains.mass_max_kg
        assert np.isfinite(ctrl_low.thrust_n)
        assert ctrl_low.thrust_n >= 0.0
        assert np.all(np.isfinite(ctrl_low.torque_body))
        assert np.isfinite(ctrl_high.thrust_n)
        assert ctrl_high.thrust_n >= 0.0
        assert np.all(np.isfinite(ctrl_high.torque_body))

    assert low_ctrl.m_hat == low_gains.mass_min_kg
    assert high_ctrl.m_hat == high_gains.mass_max_kg

    mild_heavy_state = State(
        p_ned=np.array([0.0, 0.0, 0.5], dtype=np.float64),
        v_ned=np.array([0.0, 0.0, 0.5], dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )
    low_ctrl.compute(100 * 0.05, mild_heavy_state, origin_ref)
    assert low_ctrl.m_hat > low_gains.mass_min_kg

    mild_light_state = State(
        p_ned=np.array([0.0, 0.0, -0.5], dtype=np.float64),
        v_ned=np.array([0.0, 0.0, -0.5], dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )
    high_ctrl.compute(100 * 0.05, mild_light_state, origin_ref)
    assert high_ctrl.m_hat < high_gains.mass_max_kg


def test_adaptive_backstepping_reset_restores_state() -> None:
    params = _make_params(1.5)
    default_ctrl = AdaptiveBacksteppingController(params)
    assert default_ctrl.m_hat == params.mass_kg
    assert default_ctrl._prev_t_s is None

    init_mass_kg = 1.0
    plant = QuadrotorPlant(params)
    controller = AdaptiveBacksteppingController(
        params,
        gains=default_adaptive_backstepping_gains(mass_init_kg=init_mass_kg),
    )
    assert controller.m_hat == init_mass_kg
    assert controller._prev_t_s is None

    trajectory = HoverTrajectory(
        target_p_ned=np.array([0.0, 0.0, -2.0], dtype=np.float64)
    )
    config = SimConfig(duration_s=5.0, dt_s=0.01)

    log1 = run_simulation(plant, controller, trajectory, _zero_state(), config)
    assert abs(controller.m_hat - init_mass_kg) > 0.1
    assert controller._prev_t_s is not None

    controller.reset()
    assert controller.m_hat == init_mass_kg
    assert controller._prev_t_s is None

    log2 = run_simulation(plant, controller, trajectory, _zero_state(), config)
    assert np.array_equal(log1.p_ned, log2.p_ned)
    assert np.array_equal(log1.thrust_n, log2.thrust_n)
    assert np.array_equal(log1.torque_body, log2.torque_body)
