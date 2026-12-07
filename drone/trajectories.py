from dataclasses import dataclass
from typing import Protocol

import numpy as np

from drone.types import Reference, Vec3


class Trajectory(Protocol):
    def get_reference(self, t_s: float) -> Reference: ...


@dataclass(frozen=True)
class HoverTrajectory:
    target_p_ned: Vec3
    yaw_rad: float = 0.0

    def get_reference(self, t_s: float) -> Reference:
        zeros3 = np.zeros(3, dtype=np.float64)
        return Reference(
            p_ned=self.target_p_ned,
            v_ned=zeros3,
            a_ned=zeros3,
            yaw_rad=self.yaw_rad,
            yaw_rate_radps=0.0,
        )


@dataclass(frozen=True)
class StepTrajectory:
    initial_p_ned: Vec3
    target_p_ned: Vec3
    step_time_s: float
    yaw_rad: float = 0.0

    def get_reference(self, t_s: float) -> Reference:
        zeros3 = np.zeros(3, dtype=np.float64)
        p_ned = self.initial_p_ned if t_s < self.step_time_s else self.target_p_ned
        return Reference(
            p_ned=p_ned,
            v_ned=zeros3,
            a_ned=zeros3,
            yaw_rad=self.yaw_rad,
            yaw_rate_radps=0.0,
        )


@dataclass(frozen=True)
class CircleTrajectory:
    center_p_ned: Vec3
    radius_m: float
    angular_speed_radps: float
    yaw_rad: float = 0.0

    def get_reference(self, t_s: float) -> Reference:
        angle = self.angular_speed_radps * t_s
        cos_a = float(np.cos(angle))
        sin_a = float(np.sin(angle))
        r = self.radius_m
        w = self.angular_speed_radps

        offset = np.array([r * cos_a, r * sin_a, 0.0], dtype=np.float64)
        v_ned = np.array([-r * w * sin_a, r * w * cos_a, 0.0], dtype=np.float64)
        a_ned = np.array(
            [-r * (w**2) * cos_a, -r * (w**2) * sin_a, 0.0],
            dtype=np.float64,
        )
        j_ned = np.array(
            [r * (w**3) * sin_a, -r * (w**3) * cos_a, 0.0],
            dtype=np.float64,
        )
        s_ned = np.array(
            [r * (w**4) * cos_a, r * (w**4) * sin_a, 0.0],
            dtype=np.float64,
        )
        return Reference(
            p_ned=self.center_p_ned + offset,
            v_ned=v_ned,
            a_ned=a_ned,
            yaw_rad=self.yaw_rad,
            yaw_rate_radps=0.0,
            j_ned=j_ned,
            s_ned=s_ned,
        )


@dataclass(frozen=True)
class RollercoasterTrajectory:
    center_p_ned: Vec3
    radius_m: float = 2.0
    angular_speed_radps: float = 2.6
    yaw_rad: float = 0.0

    def get_reference(self, t_s: float) -> Reference:
        angle = self.angular_speed_radps * t_s
        cos_a = float(np.cos(angle))
        sin_a = float(np.sin(angle))
        r = self.radius_m
        w = self.angular_speed_radps

        offset = np.array([r * sin_a, 0.0, r * cos_a], dtype=np.float64)
        v_ned = np.array([r * w * cos_a, 0.0, -r * w * sin_a], dtype=np.float64)
        a_ned = np.array(
            [-r * (w**2) * sin_a, 0.0, -r * (w**2) * cos_a],
            dtype=np.float64,
        )
        j_ned = np.array(
            [-r * (w**3) * cos_a, 0.0, r * (w**3) * sin_a],
            dtype=np.float64,
        )
        s_ned = np.array(
            [r * (w**4) * sin_a, 0.0, r * (w**4) * cos_a],
            dtype=np.float64,
        )
        return Reference(
            p_ned=self.center_p_ned + offset,
            v_ned=v_ned,
            a_ned=a_ned,
            yaw_rad=self.yaw_rad,
            yaw_rate_radps=0.0,
            j_ned=j_ned,
            s_ned=s_ned,
        )
