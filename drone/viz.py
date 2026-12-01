import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from numpy.typing import NDArray

from drone.sim import SimLog
from drone.so3 import rotmat_to_euler_zyx
from drone.types import Mat3

NED_TO_ENU: Mat3 = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def ned_to_enu(points_ned: NDArray[np.float64]) -> NDArray[np.float64]:
    return points_ned @ NED_TO_ENU.T


def plot_simulation(log: SimLog, show: bool = True) -> Figure:
    pos_enu = ned_to_enu(log.p_ned)
    ref_enu = ned_to_enu(log.ref_p_ned)
    euler_deg = np.rad2deg(
        np.array([rotmat_to_euler_zyx(rot) for rot in log.R_body_to_ned])
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax_pos = axes[0, 0]
    pos_labels = ["East", "North", "Altitude"]
    pos_colors = ["tab:blue", "tab:orange", "tab:green"]
    for idx, (label, color) in enumerate(zip(pos_labels, pos_colors, strict=True)):
        ax_pos.plot(log.t_s, pos_enu[:, idx], color=color, label=label)
        ax_pos.plot(
            log.t_s,
            ref_enu[:, idx],
            color=color,
            linestyle="--",
            alpha=0.7,
        )
    ax_pos.set_title("Position (ENU)")
    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("Position (m)")
    ax_pos.grid(True)
    ax_pos.legend()

    ax_att = axes[0, 1]
    for idx, label in enumerate(["Roll", "Pitch", "Yaw"]):
        ax_att.plot(log.t_s, euler_deg[:, idx], label=label)
    ax_att.set_title("Attitude (ZYX Euler)")
    ax_att.set_xlabel("Time (s)")
    ax_att.set_ylabel("Angle (deg)")
    ax_att.grid(True)
    ax_att.legend()

    ax_thrust = axes[1, 0]
    ax_thrust.plot(log.t_s, log.thrust_n, color="tab:red")
    ax_thrust.set_title("Total Thrust")
    ax_thrust.set_xlabel("Time (s)")
    ax_thrust.set_ylabel("Thrust (N)")
    ax_thrust.grid(True)

    ax_torque = axes[1, 1]
    for idx, label in enumerate(["tau_x", "tau_y", "tau_z"]):
        ax_torque.plot(log.t_s, log.torque_body[:, idx], label=label)
    ax_torque.set_title("Body Torque (FRD)")
    ax_torque.set_xlabel("Time (s)")
    ax_torque.set_ylabel("Torque (N*m)")
    ax_torque.grid(True)
    ax_torque.legend()

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def animate_3d(
    log: SimLog,
    arm_length_m: float = 0.25,
    fps: int = 30,
    show: bool = True,
) -> tuple[Figure, FuncAnimation]:
    pos_enu = ned_to_enu(log.p_ned)
    ref_enu = ned_to_enu(log.ref_p_ned)

    dt_s = float(log.t_s[1] - log.t_s[0]) if len(log.t_s) > 1 else 0.01
    stride = max(1, round(1.0 / (fps * dt_s)))
    frame_indices = np.arange(0, len(log.t_s), stride)
    interval_ms = 1000.0 * stride * dt_s

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    all_pts = np.vstack([pos_enu, ref_enu])
    center = 0.5 * (np.min(all_pts, axis=0) + np.max(all_pts, axis=0))
    half_span = 0.5 * float(np.max(np.ptp(all_pts, axis=0))) + 0.8
    ax.set_xlim(float(center[0]) - half_span, float(center[0]) + half_span)
    ax.set_ylim(float(center[1]) - half_span, float(center[1]) + half_span)
    ax.set_zlim(float(center[2]) - half_span, float(center[2]) + half_span)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title("6-DOF Quadrotor 3D Simulation")

    ax.plot(
        ref_enu[:, 0],
        ref_enu[:, 1],
        ref_enu[:, 2],
        linestyle="--",
        color="gray",
        alpha=0.6,
        label="Reference",
    )
    (trail_line,) = ax.plot([], [], [], color="tab:blue", linewidth=1.5, label="Actual")
    (arm_fwd_line,) = ax.plot([], [], [], color="red", linewidth=2.5)
    (arm_back_line,) = ax.plot([], [], [], color="black", linewidth=2.5)
    (arm_lat_line,) = ax.plot([], [], [], color="black", linewidth=2.5)
    ax.legend()

    body_fwd = np.array([arm_length_m, 0.0, 0.0], dtype=np.float64)
    body_right = np.array([0.0, arm_length_m, 0.0], dtype=np.float64)

    def _update(frame_pos: int) -> tuple[object, ...]:
        idx = int(frame_indices[frame_pos])
        p_cur = pos_enu[idx]
        rot_ned = log.R_body_to_ned[idx]

        fwd_enu = ned_to_enu(rot_ned @ body_fwd)
        right_enu = ned_to_enu(rot_ned @ body_right)

        trail_line.set_data(pos_enu[: idx + 1, 0], pos_enu[: idx + 1, 1])
        trail_line.set_3d_properties(pos_enu[: idx + 1, 2])

        arm_fwd_line.set_data(
            [p_cur[0], p_cur[0] + fwd_enu[0]],
            [p_cur[1], p_cur[1] + fwd_enu[1]],
        )
        arm_fwd_line.set_3d_properties([p_cur[2], p_cur[2] + fwd_enu[2]])

        arm_back_line.set_data(
            [p_cur[0] - fwd_enu[0], p_cur[0]],
            [p_cur[1] - fwd_enu[1], p_cur[1]],
        )
        arm_back_line.set_3d_properties([p_cur[2] - fwd_enu[2], p_cur[2]])

        arm_lat_line.set_data(
            [p_cur[0] - right_enu[0], p_cur[0] + right_enu[0]],
            [p_cur[1] - right_enu[1], p_cur[1] + right_enu[1]],
        )
        arm_lat_line.set_3d_properties(
            [p_cur[2] - right_enu[2], p_cur[2] + right_enu[2]]
        )

        return trail_line, arm_fwd_line, arm_back_line, arm_lat_line

    anim = FuncAnimation(
        fig,
        _update,
        frames=len(frame_indices),
        interval=interval_ms,
        blit=False,
        repeat=True,
    )

    if show:
        plt.show()
    return fig, anim
