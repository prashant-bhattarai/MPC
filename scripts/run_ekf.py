import numpy as np
import matplotlib.pyplot as plt

from src.config import PhysicsParams, MPCParams, EKFParams
from src.plant import CartPolePlant
from src.controller import NonlinearMPC
from src.estimator import ExtendedKalmanFilter


def run_ekf_simulation():
    rng = np.random.default_rng(42)  # Fixed seed for reproducible noise

    # Nominal model for Controller & EKF vs. mismatched Reality (friction + heavier masses)
    nominal_physics = PhysicsParams()
    real_physics = PhysicsParams(M=1.10, m=0.115, b_x=0.15, b_theta=0.01)
    mpc_cfg = MPCParams()
    ekf_cfg = EKFParams()

    plant = CartPolePlant(real_physics, mpc_cfg.dt)
    controller = NonlinearMPC(nominal_physics, mpc_cfg)
    ekf = ExtendedKalmanFilter(nominal_physics, ekf_cfg, mpc_cfg.dt)

    init_state = np.array([0.0, 0.0, np.pi, 0.0])
    true_state = plant.reset(init_state)
    ekf.reset(init_state)
    controller.initialize_guess(init_state)

    time_limit = 8.5
    steps = int(time_limit / mpc_cfg.dt)
    pokes = {int(4.0 / mpc_cfg.dt): +2.5, int(6.2 / mpc_cfg.dt): -3.0}

    true_hist, est_hist, meas_hist, solve_times = [], [], [], []

    for i in range(steps):
        if i in pokes:
            true_state = plant.apply_impulse(delta_theta_dot=pokes[i])

        # Noisy position-only sensor reading: z = [x + noise, theta + noise]
        z = np.array([
            true_state[0] + rng.normal(0.0, ekf_cfg.sigma_x),
            true_state[2] + rng.normal(0.0, ekf_cfg.sigma_theta),
        ])

        # EKF Update: fuse noisy measurement with last frame's prediction
        x_hat = ekf.update(z)

        # NMPC solves using ONLY the EKF estimate (never sees true_state!)
        force, _, solve_ms, _ = controller.compute_control(x_hat)

        true_hist.append(true_state.copy())
        est_hist.append(x_hat.copy())
        meas_hist.append(z.copy())
        solve_times.append(solve_ms)

        # Reality forward, then EKF Predicts forward using the applied force
        true_state = plant.step(force)
        ekf.predict(force)

    true_hist = np.array(true_hist)
    est_hist = np.array(est_hist)
    meas_hist = np.array(meas_hist)
    t = np.arange(steps) * mpc_cfg.dt

    # Quantitative estimation accuracy (RMSE)
    rmse = np.sqrt(np.mean((true_hist - est_hist) ** 2, axis=0))
    print(f"Avg NMPC solve: {np.mean(solve_times):.2f} ms")
    print(
        f"EKF RMSE -> x: {rmse[0]:.4f} m | x_dot: {rmse[1]:.4f} m/s | "
        f"theta: {rmse[2]:.4f} rad | theta_dot: {rmse[3]:.4f} rad/s"
    )

    plot_ekf_diagnostics(t, true_hist, est_hist, meas_hist, mpc_cfg.dt)

#Plot True vs. EKF Estimate vs. Noisy Measurements & Naive Finite Differences.
def plot_ekf_diagnostics(t, true_hist, est_hist, meas_hist, dt):
    # Naive finite-difference velocity from raw noisy encoders (to show why EKF is needed)
    naive_xdot = np.gradient(meas_hist[:, 0], dt)
    naive_thdot = np.gradient(meas_hist[:, 1], dt)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    fig.suptitle("Output-Feedback NMPC + Extended Kalman Filter (Hidden Velocities)", fontsize=14)

    # Panel 1: Cart Position x (Measured)
    axes[0, 0].plot(t, meas_hist[:, 0], '.', color='lightgray', markersize=3, label='Noisy Encoder')
    axes[0, 0].plot(t, true_hist[:, 0], 'k-', linewidth=1.8, label='True x')
    axes[0, 0].plot(t, est_hist[:, 0], 'c--', linewidth=1.5, label='EKF Estimate')
    axes[0, 0].set_ylabel("Cart Position x (m)")
    axes[0, 0].legend(loc='upper right')
    axes[0, 0].grid(True, alpha=0.4)

    # Panel 2: Pole Angle theta (Measured)
    axes[0, 1].plot(t, meas_hist[:, 1], '.', color='lightgray', markersize=3, label='Noisy Encoder')
    axes[0, 1].plot(t, true_hist[:, 2], 'k-', linewidth=1.8, label='True theta')
    axes[0, 1].plot(t, est_hist[:, 2], 'c--', linewidth=1.5, label='EKF Estimate')
    axes[0, 1].set_ylabel("Pole Angle theta (rad)")
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(True, alpha=0.4)

    # Panel 3: Cart Velocity x_dot (UNMEASURED!)
    axes[1, 0].plot(t, naive_xdot, color='salmon', alpha=0.5, linewidth=1.0, label='Naive Finite Diff')
    axes[1, 0].plot(t, true_hist[:, 1], 'k-', linewidth=1.8, label='True x_dot (Hidden)')
    axes[1, 0].plot(t, est_hist[:, 1], 'c--', linewidth=1.5, label='EKF Estimate')
    axes[1, 0].set_ylabel("Cart Velocity x_dot (m/s)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].legend(loc='upper right')
    axes[1, 0].grid(True, alpha=0.4)

    # Panel 4: Pole Angular Velocity theta_dot (UNMEASURED!)
    axes[1, 1].plot(t, naive_thdot, color='salmon', alpha=0.5, linewidth=1.0, label='Naive Finite Diff')
    axes[1, 1].plot(t, true_hist[:, 3], 'k-', linewidth=1.8, label='True theta_dot (Hidden)')
    axes[1, 1].plot(t, est_hist[:, 3], 'c--', linewidth=1.5, label='EKF Estimate')
    axes[1, 1].set_ylabel("Angular Velocity theta_dot (rad/s)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].legend(loc='upper right')
    axes[1, 1].grid(True, alpha=0.4)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_ekf_simulation()