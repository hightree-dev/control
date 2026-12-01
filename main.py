import numpy as np

from drone.controllers.pid import CascadedPIDController
from drone.plant import QuadrotorPlant
from drone.sim import SimConfig, compute_metrics, run_simulation
from drone.trajectories import StepTrajectory
from drone.types import DroneParams, State


def main() -> None:
    params = DroneParams(
        mass_kg=1.5,
        inertia_body=np.diag([0.02, 0.02, 0.04]).astype(np.float64),
        gravity_mps2=9.81,
    )
    plant = QuadrotorPlant(params)
    controller = CascadedPIDController(params)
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


if __name__ == "__main__":
    main()
