import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from config import PhysicsParams, MPCParams
from plant import CartPolePlant
from controller import NonlinearMPC


def run_simulation():
    physics = PhysicsParams()
    mpc_cfg = MPCParams()

    plant = CartPolePlant(physics, mpc_cfg.dt)
    controller = NonlinearMPC(physics, mpc_cfg)

    state = plant.reset(np.array([0.0, 0.0, np.pi, 0.0]))
    controller.initialize_guess(state)

    time_limit = 6.0
    steps = int(time_limit / mpc_cfg.dt)

    history, force_history, pred_history, solve_times = [], [], [], []

    for _ in range(steps):
        history.append(state.copy())

        force, X_pred, solve_ms = controller.compute_control(state)
        force_history.append(force)
        pred_history.append(X_pred)
        solve_times.append(solve_ms)

        state = plant.step(force)

    history = np.array(history)
    print(
        f"Avg solve: {np.mean(solve_times):.2f} ms | "
        f"Max: {np.max(solve_times):.2f} ms | "
        f"Budget: {mpc_cfg.dt * 1000:.0f} ms"
    )
    animate_results(history, pred_history, physics, mpc_cfg)


def animate_results(history, pred_history, physics: PhysicsParams, mpc_cfg: MPCParams):
    fig, ax = plt.subplots()
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.grid()
    ax.set_title("Nonlinear MPC Swing-Up (Cyan = Predicted Horizon)")

    ax.plot([-2.0, 2.0], [0, 0], 'k-')
    ax.axvline(-physics.x_max, color='gray', linestyle='--', linewidth=1.5, label='Track Wall')
    ax.axvline(physics.x_max, color='gray', linestyle='--', linewidth=1.5)

    ghost_line, = ax.plot([], [], 'c--', linewidth=2, alpha=0.8, label='MPC Plan (1.8s)')
    cart_dot, = ax.plot([], [], 'bs', markersize=18)
    pendulum_line, = ax.plot([], [], 'r-', linewidth=3)
    ax.legend(loc='upper right')

    def animate(i):
        x, _, theta, _ = history[i]
        cart_dot.set_data([x], [0])
        pendulum_line.set_data(
            [x, x + physics.l * np.sin(theta)],
            [0, physics.l * np.cos(theta)],
        )

        pred = pred_history[i]
        ghost_x = pred[0, :] + physics.l * np.sin(pred[2, :])
        ghost_y = physics.l * np.cos(pred[2, :])
        ghost_line.set_data(ghost_x, ghost_y)
        return cart_dot, pendulum_line, ghost_line

    ani = animation.FuncAnimation(
        fig, animate, frames=len(history), interval=mpc_cfg.dt * 1000, blit=False
    )
    plt.show()


if __name__ == "__main__":
    run_simulation()