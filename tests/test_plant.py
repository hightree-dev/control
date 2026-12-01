import numpy as np

from drone.plant import QuadrotorPlant
from drone.so3 import euler_zyx_to_rotmat
from drone.types import ControlInput, DroneParams, State


def _default_params() -> DroneParams:
    inertia = np.diag([0.02, 0.02, 0.04]).astype(np.float64)
    return DroneParams(mass_kg=1.5, inertia_body=inertia, gravity_mps2=9.81)


def _zero_state() -> State:
    return State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )


def test_hovering_equilibrium() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    state = _zero_state()
    hover_ctrl = ControlInput(
        thrust_n=params.mass_kg * params.gravity_mps2,
        torque_body=np.zeros(3, dtype=np.float64),
    )

    for _ in range(100):
        state = plant.step(state, hover_ctrl, dt_s=0.01)

    assert np.allclose(state.p_ned, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(state.v_ned, np.zeros(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(state.R_body_to_ned, np.eye(3, dtype=np.float64), atol=1e-12)
    assert np.allclose(state.omega_body, np.zeros(3, dtype=np.float64), atol=1e-12)


def test_free_fall_matches_analytic_solution() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    state = _zero_state()
    zero_ctrl = ControlInput(
        thrust_n=0.0,
        torque_body=np.zeros(3, dtype=np.float64),
    )

    dt_s = 0.01
    steps = 100
    for _ in range(steps):
        state = plant.step(state, zero_ctrl, dt_s=dt_s)

    total_time = dt_s * steps
    expected_pz = 0.5 * params.gravity_mps2 * (total_time**2)
    expected_vz = params.gravity_mps2 * total_time

    assert np.allclose(
        state.p_ned,
        np.array([0.0, 0.0, expected_pz], dtype=np.float64),
        atol=1e-10,
    )
    assert np.allclose(
        state.v_ned,
        np.array([0.0, 0.0, expected_vz], dtype=np.float64),
        atol=1e-10,
    )


def test_tilted_thrust_accelerates_horizontally() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    pitch_rad = -0.2
    rot_tilted = euler_zyx_to_rotmat(0.0, pitch_rad, 0.0)
    state = State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=rot_tilted,
        omega_body=np.zeros(3, dtype=np.float64),
    )
    thrust_n = (params.mass_kg * params.gravity_mps2) / float(np.cos(pitch_rad))
    ctrl = ControlInput(
        thrust_n=thrust_n,
        torque_body=np.zeros(3, dtype=np.float64),
    )

    _, v_dot_ned, _, _ = plant.state_derivatives(state, ctrl)
    assert v_dot_ned[0] > 0.0
    assert np.isclose(v_dot_ned[1], 0.0, atol=1e-12)
    assert np.isclose(v_dot_ned[2], 0.0, atol=1e-12)


def test_so3_orthogonality_over_long_rotation() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    state = _zero_state()
    ctrl = ControlInput(
        thrust_n=params.mass_kg * params.gravity_mps2,
        torque_body=np.array([0.05, -0.03, 0.02], dtype=np.float64),
    )

    for _ in range(1000):
        state = plant.step(state, ctrl, dt_s=0.01)

    rot = state.R_body_to_ned
    assert np.allclose(rot.T @ rot, np.eye(3, dtype=np.float64), atol=1e-12)
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-12)


def test_torque_free_conservation_of_energy_and_momentum() -> None:
    inertia = np.diag([0.015, 0.025, 0.04]).astype(np.float64)
    params = DroneParams(mass_kg=1.5, inertia_body=inertia, gravity_mps2=9.81)
    plant = QuadrotorPlant(params)
    omega0 = np.array([1.2, -0.8, 0.5], dtype=np.float64)
    state = State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=omega0,
    )
    ctrl = ControlInput(
        thrust_n=0.0,
        torque_body=np.zeros(3, dtype=np.float64),
    )

    energy0 = 0.5 * float(omega0 @ (inertia @ omega0))
    momentum_norm0 = float(np.linalg.norm(inertia @ omega0))

    for _ in range(500):
        state = plant.step(state, ctrl, dt_s=0.005)

    omega_final = state.omega_body
    energy_final = 0.5 * float(omega_final @ (inertia @ omega_final))
    momentum_norm_final = float(np.linalg.norm(inertia @ omega_final))

    assert np.isclose(energy_final, energy0, atol=1e-8)
    assert np.isclose(momentum_norm_final, momentum_norm0, atol=1e-8)


def test_input_affine_matches_derivatives() -> None:
    params = _default_params()
    plant = QuadrotorPlant(params)
    state = State(
        p_ned=np.array([1.0, -2.0, -3.0], dtype=np.float64),
        v_ned=np.array([0.5, -0.3, 0.1], dtype=np.float64),
        R_body_to_ned=euler_zyx_to_rotmat(0.2, -0.15, 0.7),
        omega_body=np.array([0.4, -0.6, 0.2], dtype=np.float64),
    )
    ctrl = ControlInput(
        thrust_n=16.0,
        torque_body=np.array([0.08, -0.04, 0.02], dtype=np.float64),
    )

    _, v_dot, _, omega_dot = plant.state_derivatives(state, ctrl)
    expected = np.concatenate([v_dot, omega_dot]).astype(np.float64)

    u_vec = np.array(
        [
            ctrl.thrust_n,
            float(ctrl.torque_body[0]),
            float(ctrl.torque_body[1]),
            float(ctrl.torque_body[2]),
        ],
        dtype=np.float64,
    )
    affine = plant.drift_accel(state) + plant.input_matrix(state) @ u_vec
    assert np.allclose(affine, expected, atol=1e-12)
