import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from drone.controllers.pid import CascadedPIDController
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, SimLog, run_simulation
from drone.trajectories import StepTrajectory
from drone.types import DroneParams, State
from drone.viz import NED_TO_ENU, animate_3d, ned_to_enu, plot_simulation


def _sample_log() -> SimLog:
    params = DroneParams(
        mass_kg=1.5,
        inertia_body=np.diag([0.02, 0.02, 0.04]).astype(np.float64),
        gravity_mps2=9.81,
    )
    plant = QuadrotorPlant(params)
    controller = CascadedPIDController(params)
    trajectory = StepTrajectory(
        initial_p_ned=np.zeros(3, dtype=np.float64),
        target_p_ned=np.array([1.0, -1.0, -2.0], dtype=np.float64),
        step_time_s=0.1,
    )
    initial_state = State(
        p_ned=np.zeros(3, dtype=np.float64),
        v_ned=np.zeros(3, dtype=np.float64),
        R_body_to_ned=np.eye(3, dtype=np.float64),
        omega_body=np.zeros(3, dtype=np.float64),
    )
    return run_simulation(
        plant,
        controller,
        trajectory,
        initial_state,
        SimConfig(duration_s=0.5, dt_s=0.01),
    )


def test_ned_to_enu_conversion() -> None:
    assert np.isclose(np.linalg.det(NED_TO_ENU), 1.0, atol=1e-12)
    single = np.array([2.0, -3.0, -5.0], dtype=np.float64)
    assert np.allclose(ned_to_enu(single), np.array([-3.0, 2.0, 5.0]))

    batch = np.array([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]], dtype=np.float64)
    expected = np.array([[2.0, 1.0, 3.0], [-5.0, 4.0, -6.0]], dtype=np.float64)
    assert np.allclose(ned_to_enu(batch), expected)


def test_plot_simulation_headless() -> None:
    log = _sample_log()
    fig = plot_simulation(log, show=False)
    assert len(fig.axes) == 4
    plt.close(fig)


def test_animate_3d_headless() -> None:
    log = _sample_log()
    fig, anim = animate_3d(log, show=False)
    anim._func(0)
    anim._func(1)
    plt.close(fig)
