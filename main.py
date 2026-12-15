import argparse

import numpy as np

from drone.controllers.adaptive_backstepping import AdaptiveBacksteppingController
from drone.controllers.backstepping import BacksteppingController
from drone.controllers.fbl import FeedbackLinearizationController
from drone.controllers.full_backstepping import FullBacksteppingController
from drone.controllers.ismc import ISMCController
from drone.controllers.pid import CascadedPIDController
from drone.controllers.smc import SMCController
from drone.plant import QuadrotorPlant
from drone.sim import Controller, SimConfig, compute_metrics, run_simulation
from drone.trajectories import (
    CircleTrajectory,
    RollercoasterTrajectory,
    StepTrajectory,
    Trajectory,
)
from drone.types import DroneParams, State
from drone.viz import animate_3d, plot_simulation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        choices=[
            "pid",
            "fbl",
            "backstepping",
            "adaptive_backstepping",
            "full-backstepping",
            "smc",
            "ismc",
        ],
        default="pid",
    )
    parser.add_argument(
        "--trajectory",
        choices=["step", "circle", "rollercoaster"],
        default="step",
    )
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    params = DroneParams(
        mass_kg=1.5,
        inertia_body=np.diag([0.02, 0.02, 0.04]).astype(np.float64),
        gravity_mps2=9.81,
    )
    plant = QuadrotorPlant(params)
    controller: Controller
    if args.controller == "fbl":
        controller = FeedbackLinearizationController(params)
    elif args.controller == "backstepping":
        controller = BacksteppingController(params)
    elif args.controller == "adaptive_backstepping":
        controller = AdaptiveBacksteppingController(params)
    elif args.controller == "full-backstepping":
        controller = FullBacksteppingController(params)
    elif args.controller == "smc":
        controller = SMCController(params)
    elif args.controller == "ismc":
        controller = ISMCController(params)
    else:
        controller = CascadedPIDController(params)

    trajectory: Trajectory
    if args.trajectory == "circle":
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
    elif args.trajectory == "rollercoaster":
        trajectory = RollercoasterTrajectory(
            center_p_ned=np.array([0.0, 0.0, -3.5], dtype=np.float64),
            radius_m=2.0,
            angular_speed_radps=2.6,
        )
        ref0 = trajectory.get_reference(0.0)
        initial_state = State(
            p_ned=ref0.p_ned,
            v_ned=ref0.v_ned,
            R_body_to_ned=np.eye(3, dtype=np.float64),
            omega_body=np.zeros(3, dtype=np.float64),
        )
    else:
        trajectory = StepTrajectory(
            initial_p_ned=np.zeros(3, dtype=np.float64),
            target_p_ned=np.array([2.0, -1.0, -3.0], dtype=np.float64),
            step_time_s=0.5,
        )
        initial_state = State(
            p_ned=np.zeros(3, dtype=np.float64),
            v_ned=np.zeros(3, dtype=np.float64),
            R_body_to_ned=np.eye(3, dtype=np.float64),
            omega_body=np.zeros(3, dtype=np.float64),
        )

    config = SimConfig(duration_s=10.0, dt_s=0.01)
    log = run_simulation(plant, controller, trajectory, initial_state, config)
    metrics = compute_metrics(log)

    print(f"pos_rmse_m: {metrics.pos_rmse_m:.4f}")
    print(f"max_pos_error_m: {metrics.max_pos_error_m:.4f}")
    print(f"final_pos_error_m: {metrics.final_pos_error_m:.4f}")
    print(f"control_effort: {metrics.control_effort:.2f}")

    if not args.no_plot:
        plot_simulation(log, show=False)
        animate_3d(log, show=True)


if __name__ == "__main__":
    main()
