import numpy as np

from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.trajectories import CircleTrajectory, HoverTrajectory, StepTrajectory
from drone.types import ControlInput, DroneParams, Reference, State


class _ConstantHoverController:
    def __init__(self, hover_thrust_n: float) -> None:
        self._hover_thrust_n = hover_thrust_n

    def reset(self) -> None:
        pass

    def compute(self, t_s: float, state: State, ref: Reference) -> ControlInput:
        return ControlInput(
            thrust_n=self._hover_thrust_n,
            torque_body=np.zeros(3, dtype=np.float64),
        )


def test_hover_and_step_trajectories() -> None:
    target = np.array([1.0, -2.0, -5.0], dtype=np.float64)
    hover = HoverTrajectory(target_p_ned=target, yaw_rad=0.5)
    ref_hover = hover.get_reference(3.5)
    assert np.allclose(ref_hover.p_ned, target)
    assert np.allclose(ref_hover.v_ned, np.zeros(3, dtype=np.float64))
    assert np.allclose(ref_hover.a_ned, np.zeros(3, dtype=np.float64))
    assert ref_hover.yaw_rad == 0.5

    initial = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    step = StepTrajectory(initial_p_ned=initial, target_p_ned=target, step_time_s=2.0)
    assert np.allclose(step.get_reference(1.99).p_ned, initial)
    assert np.allclose(step.get_reference(2.0).p_ned, target)


def test_circle_trajectory_kinematic_consistency() -> None:
    center = np.array([1.0, -1.0, -4.0], dtype=np.float64)
    traj = CircleTrajectory(
        center_p_ned=center,
        radius_m=2.0,
        angular_speed_radps=0.8,
    )

    eps = 1e-5
    for t_s in [0.0, 0.7, 2.3]:
        ref = traj.get_reference(t_s)
        ref_plus = traj.get_reference(t_s + eps)
        ref_minus = traj.get_reference(t_s - eps)

        radial_dist = float(np.linalg.norm(ref.p_ned - center))
        assert np.isclose(radial_dist, 2.0, atol=1e-12)

        v_fd = (ref_plus.p_ned - ref_minus.p_ned) / (2.0 * eps)
        a_fd = (ref_plus.v_ned - ref_minus.v_ned) / (2.0 * eps)
        assert np.allclose(ref.v_ned, v_fd, atol=1e-6)
        assert np.allclose(ref.a_ned, a_fd, atol=1e-6)


def test_run_simulation_hover_controller_zero_error() -> None:
    inertia = np.diag([0.02, 0.02, 0.04]).astype(np.float64)
    params = DroneParams(mass_kg=1.5, inertia_body=inertia, gravity_mps2=9.81)
    plant = QuadrotorPlant(params)

    target_p = np.array([0.0, 0.0, -5.0], dtype=np.float64)
    initial_state = State(
        p_ned=target_p,
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )

    hover_thrust = params.mass_kg * params.gravity_mps2
    controller = _ConstantHoverController(hover_thrust_n=hover_thrust)
    trajectory = HoverTrajectory(target_p_ned=target_p)
    config = SimConfig(duration_s=1.0, dt_s=0.01)

    log = run_simulation(plant, controller, trajectory, initial_state, config)
    assert log.t_s.shape == (100,)
    assert log.p_ned.shape == (100, 3)
    assert log.R_body_to_ned.shape == (100, 3, 3)
    assert log.thrust_n.shape == (100,)
    assert log.torque_body.shape == (100, 3)

    metrics = compute_metrics(log)
    assert np.isclose(metrics.pos_rmse_m, 0.0, atol=1e-12)
    assert np.isclose(metrics.max_pos_error_m, 0.0, atol=1e-12)
    assert np.isclose(metrics.final_pos_error_m, 0.0, atol=1e-12)
    expected_effort = (hover_thrust**2) * 1.0
    assert np.isclose(metrics.control_effort, expected_effort, atol=1e-10)
