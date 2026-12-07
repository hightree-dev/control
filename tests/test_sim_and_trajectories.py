import numpy as np

from drone.controllers.backstepping import BacksteppingController
from drone.controllers.fbl import FeedbackLinearizationController
from drone.controllers.pid import CascadedPIDController
from drone.plant import E3_NED, QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.trajectories import (
    CircleTrajectory,
    HoverTrajectory,
    RollercoasterTrajectory,
    StepTrajectory,
)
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
        j_fd = (ref_plus.a_ned - ref_minus.a_ned) / (2.0 * eps)
        s_fd = (ref_plus.j_ned - ref_minus.j_ned) / (2.0 * eps)
        assert np.allclose(ref.v_ned, v_fd, atol=1e-6)
        assert np.allclose(ref.a_ned, a_fd, atol=1e-6)
        assert np.allclose(ref.j_ned, j_fd, atol=1e-5)
        assert np.allclose(ref.s_ned, s_fd, atol=1e-4)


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


def test_rollercoaster_trajectory_kinematic_consistency() -> None:
    center = np.array([0.0, 0.0, -3.5], dtype=np.float64)
    traj = RollercoasterTrajectory(
        center_p_ned=center,
        radius_m=2.0,
        angular_speed_radps=2.6,
    )
    r = traj.radius_m
    w = traj.angular_speed_radps
    gravity_mps2 = 9.81

    eps = 1e-5
    for t_s in [0.0, 0.25, 0.6, 0.95, 1.2, 1.55, 2.1]:
        ref = traj.get_reference(t_s)
        ref_plus = traj.get_reference(t_s + eps)
        ref_minus = traj.get_reference(t_s - eps)

        offset = ref.p_ned - center
        assert np.isclose(float(np.linalg.norm(offset)), r, atol=1e-12)
        assert np.isclose(float(ref.p_ned[1]), 0.0, atol=1e-12)
        assert np.isclose(float(ref.v_ned[1]), 0.0, atol=1e-12)
        assert np.isclose(float(ref.a_ned[1]), 0.0, atol=1e-12)
        assert ref.p_ned[2] <= -1.5 + 1e-12
        assert ref.p_ned[2] >= -5.5 - 1e-12
        assert ref.yaw_rad == 0.0
        assert ref.yaw_rate_radps == 0.0

        v_fd = (ref_plus.p_ned - ref_minus.p_ned) / (2.0 * eps)
        a_fd = (ref_plus.v_ned - ref_minus.v_ned) / (2.0 * eps)
        j_fd = (ref_plus.a_ned - ref_minus.a_ned) / (2.0 * eps)
        s_fd = (ref_plus.j_ned - ref_minus.j_ned) / (2.0 * eps)
        assert np.allclose(ref.v_ned, v_fd, atol=1e-5)
        assert np.allclose(ref.a_ned, a_fd, atol=1e-4)
        assert np.allclose(ref.j_ned, j_fd, atol=1e-3)
        assert np.allclose(ref.s_ned, s_fd, atol=1e-2)
        assert np.isclose(float(np.dot(offset, ref.v_ned)), 0.0, atol=1e-12)
        assert np.allclose(ref.a_ned, -(w**2) * offset, atol=1e-12)

    period_s = 2.0 * np.pi / w
    ref_bottom = traj.get_reference(0.0)
    ref_end = traj.get_reference(period_s)
    assert np.allclose(ref_bottom.p_ned, np.array([0.0, 0.0, -1.5], dtype=np.float64))
    assert np.allclose(ref_bottom.v_ned, np.array([r * w, 0.0, 0.0], dtype=np.float64))
    assert np.allclose(
        ref_bottom.a_ned, np.array([0.0, 0.0, -r * (w**2)], dtype=np.float64)
    )
    assert np.allclose(ref_bottom.p_ned, ref_end.p_ned, atol=1e-12)
    assert np.allclose(ref_bottom.v_ned, ref_end.v_ned, atol=1e-12)
    assert np.allclose(ref_bottom.a_ned, ref_end.a_ned, atol=1e-12)

    ref_top = traj.get_reference(0.5 * period_s)
    assert np.allclose(ref_top.p_ned, np.array([0.0, 0.0, -5.5], dtype=np.float64))
    assert np.allclose(ref_top.v_ned, np.array([-r * w, 0.0, 0.0], dtype=np.float64))
    assert np.allclose(
        ref_top.a_ned, np.array([0.0, 0.0, r * (w**2)], dtype=np.float64)
    )

    centripetal_mps2 = r * (w**2)
    assert centripetal_mps2 > gravity_mps2

    specific_thrust_bottom = gravity_mps2 * E3_NED - ref_bottom.a_ned
    specific_thrust_top = gravity_mps2 * E3_NED - ref_top.a_ned
    assert float(specific_thrust_bottom[2]) > 0.0
    assert float(specific_thrust_top[2]) < 0.0

    theta_horizontal = float(np.arccos(-gravity_mps2 / centripetal_mps2))
    ref_horiz_up = traj.get_reference(theta_horizontal / w)
    specific_thrust_horiz_up = gravity_mps2 * E3_NED - ref_horiz_up.a_ned
    assert np.isclose(float(specific_thrust_horiz_up[2]), 0.0, atol=1e-12)
    assert float(specific_thrust_horiz_up[0]) > 0.0

    ref_horiz_down = traj.get_reference((2.0 * np.pi - theta_horizontal) / w)
    specific_thrust_horiz_down = gravity_mps2 * E3_NED - ref_horiz_down.a_ned
    assert np.isclose(float(specific_thrust_horiz_down[2]), 0.0, atol=1e-12)
    assert float(specific_thrust_horiz_down[0]) < 0.0


def test_rollercoaster_simulation_controllers() -> None:
    params = DroneParams(
        mass_kg=1.5,
        inertia_body=np.diag([0.02, 0.02, 0.04]).astype(np.float64),
        gravity_mps2=9.81,
    )
    plant = QuadrotorPlant(params)
    traj = RollercoasterTrajectory(
        center_p_ned=np.array([0.0, 0.0, -3.5], dtype=np.float64),
        radius_m=2.0,
        angular_speed_radps=2.6,
    )
    ref0 = traj.get_reference(0.0)
    initial_state = State(
        p_ned=ref0.p_ned,
        v_ned=ref0.v_ned,
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )
    config = SimConfig(duration_s=10.0, dt_s=0.01)

    pid_log = run_simulation(
        plant, CascadedPIDController(params), traj, initial_state, config
    )
    bs_log = run_simulation(
        plant, BacksteppingController(params), traj, initial_state, config
    )
    fbl_log = run_simulation(
        plant, FeedbackLinearizationController(params), traj, initial_state, config
    )

    for log in (pid_log, bs_log, fbl_log):
        assert np.all(np.isfinite(log.p_ned))
        assert np.all(np.isfinite(log.v_ned))
        assert np.all(np.isfinite(log.R_body_to_ned))
        assert np.all(log.thrust_n >= 0.0)
        rot_t_rot = np.einsum("nji,njk->nik", log.R_body_to_ned, log.R_body_to_ned)
        assert np.allclose(rot_t_rot, np.eye(3, dtype=np.float64), atol=1e-6)
        assert np.allclose(np.linalg.det(log.R_body_to_ned), 1.0, atol=1e-6)
        metrics = compute_metrics(log)
        assert np.isfinite(metrics.pos_rmse_m)
        assert np.isfinite(metrics.max_pos_error_m)
        assert np.isfinite(metrics.final_pos_error_m)
        assert np.isfinite(metrics.control_effort)
