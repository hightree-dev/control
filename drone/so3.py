import numpy as np

from drone.types import Mat3, Vec3


def hat(vec: Vec3) -> Mat3:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def vee(skew_mat: Mat3) -> Vec3:
    return np.array(
        [
            skew_mat[2, 1],
            skew_mat[0, 2],
            skew_mat[1, 0],
        ],
        dtype=np.float64,
    )


def exp_so3(rotvec: Vec3) -> Mat3:
    theta = float(np.linalg.norm(rotvec))
    skew = hat(rotvec)
    if theta < 1e-8:
        a = 1.0 - (theta**2) / 6.0
        b = 0.5 - (theta**2) / 24.0
    else:
        a = float(np.sin(theta)) / theta
        b = (1.0 - float(np.cos(theta))) / (theta**2)
    return np.eye(3, dtype=np.float64) + a * skew + b * (skew @ skew)


def project_so3(mat: Mat3) -> Mat3:
    u, _, vt = np.linalg.svd(mat)
    rotmat = u @ vt
    if float(np.linalg.det(rotmat)) < 0.0:
        u_fixed = u.copy()
        u_fixed[:, -1] *= -1.0
        rotmat = u_fixed @ vt
    return rotmat


def euler_zyx_to_rotmat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> Mat3:
    cr, sr = float(np.cos(roll_rad)), float(np.sin(roll_rad))
    cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
    cy, sy = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def rotmat_to_euler_zyx(R_body_to_ned: Mat3) -> Vec3:
    sin_pitch = float(np.clip(-R_body_to_ned[2, 0], -1.0, 1.0))
    pitch_rad = float(np.arcsin(sin_pitch))
    roll_rad = float(np.arctan2(R_body_to_ned[2, 1], R_body_to_ned[2, 2]))
    yaw_rad = float(np.arctan2(R_body_to_ned[1, 0], R_body_to_ned[0, 0]))
    return np.array([roll_rad, pitch_rad, yaw_rad], dtype=np.float64)
