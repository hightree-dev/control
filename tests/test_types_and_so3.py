from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from drone.so3 import (
    euler_zyx_to_rotmat,
    exp_so3,
    hat,
    project_so3,
    rotmat_to_euler_zyx,
    vee,
)
from drone.types import ControlInput, DroneParams, Reference, State


def test_dataclasses_are_frozen() -> None:
    eye3 = np.eye(3, dtype=np.float64)
    zeros3 = np.zeros(3, dtype=np.float64)

    params = DroneParams(mass_kg=1.5, inertia_body=eye3)
    state = State(p_ned=zeros3, v_ned=zeros3, R_body_to_ned=eye3, omega_body=zeros3)
    ctrl = ControlInput(thrust_n=14.715, torque_body=zeros3)
    ref = Reference(p_ned=zeros3, v_ned=zeros3, a_ned=zeros3)

    with pytest.raises(FrozenInstanceError):
        params.mass_kg = 2.0
    with pytest.raises(FrozenInstanceError):
        state.p_ned = zeros3
    with pytest.raises(FrozenInstanceError):
        ctrl.thrust_n = 0.0
    with pytest.raises(FrozenInstanceError):
        ref.yaw_rad = 1.0


def test_hat_vee_roundtrip_and_cross_product() -> None:
    a = np.array([1.2, -0.5, 2.3], dtype=np.float64)
    b = np.array([-0.7, 3.1, 0.4], dtype=np.float64)

    skew_a = hat(a)
    assert np.allclose(skew_a + skew_a.T, np.zeros((3, 3), dtype=np.float64))
    assert np.allclose(vee(skew_a), a)
    assert np.allclose(skew_a @ b, np.cross(a, b))


def test_exp_so3_invariants() -> None:
    vectors = [
        np.zeros(3, dtype=np.float64),
        np.array([1e-10, -2e-10, 1.5e-10], dtype=np.float64),
        np.array([0.3, -0.7, 1.1], dtype=np.float64),
    ]
    for rotvec in vectors:
        rotmat = exp_so3(rotvec)
        assert np.allclose(rotmat.T @ rotmat, np.eye(3, dtype=np.float64), atol=1e-12)
        assert np.isclose(np.linalg.det(rotmat), 1.0, atol=1e-12)
        if np.linalg.norm(rotvec) > 0.0:
            assert np.allclose(rotmat @ rotvec, rotvec, atol=1e-12)


def test_exp_so3_known_axis_rotations() -> None:
    half_pi = 0.5 * np.pi
    rx = exp_so3(np.array([half_pi, 0.0, 0.0], dtype=np.float64))
    ry = exp_so3(np.array([0.0, half_pi, 0.0], dtype=np.float64))
    rz = exp_so3(np.array([0.0, 0.0, half_pi], dtype=np.float64))

    assert np.allclose(
        rx @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-12
    )
    assert np.allclose(
        ry @ np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), atol=1e-12
    )
    assert np.allclose(
        rz @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12
    )


def test_project_so3_restores_orthogonality() -> None:
    rng = np.random.default_rng(42)
    rotmat = exp_so3(np.array([0.4, -0.2, 0.8], dtype=np.float64))
    perturbed = rotmat + 1e-3 * rng.standard_normal((3, 3))

    projected = project_so3(perturbed)
    assert np.allclose(projected.T @ projected, np.eye(3, dtype=np.float64), atol=1e-12)
    assert np.isclose(np.linalg.det(projected), 1.0, atol=1e-12)


def test_euler_zyx_roundtrip() -> None:
    angles = np.array([0.25, -0.4, 1.1], dtype=np.float64)
    rotmat = euler_zyx_to_rotmat(float(angles[0]), float(angles[1]), float(angles[2]))

    assert np.allclose(rotmat.T @ rotmat, np.eye(3, dtype=np.float64), atol=1e-12)
    assert np.isclose(np.linalg.det(rotmat), 1.0, atol=1e-12)

    recovered = rotmat_to_euler_zyx(rotmat)
    assert np.allclose(recovered, angles, atol=1e-12)
