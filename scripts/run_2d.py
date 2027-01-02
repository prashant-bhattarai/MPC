import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from src.config import PhysicsParams, MPCParams
from src.plant import CartPolePlant
from src.controller import NonlinearMPC


def run_simulation():
    controller_physics = PhysicsParams()
    real_physics = PhysicsParams(
        M=1.10,
        m=0.115,
        b_x=0.15,
        b_theta=0.01,
    )
    mpc_cfg = MPCParams()

    plant = CartPolePlant(real_physics, mpc_cfg.dt)
    controller = NonlinearMPC(controller_physics, mpc_cfg)

    state = plant.reset(np.array([0.0, 0.0, np.pi, 0.0]))
    controller.initialize_guess(state)

    time_limit = 8.5
    steps = int(time_limit / mpc_cfg.dt)

    pokes = {
        int(4.0 / mpc_cfg.dt): +2.5,
        int(6.2 / mpc_cfg.dt): -3.0,
    }

    history, force_history, pred_history, solve_times, slack_history = [], [], [], [], []

    for i in range(steps):
        if i in pokes:
            state = plant.apply_impulse(delta_theta_dot=pokes[i])

        history.append(state.copy())

        force, X_pred, solve_ms, max_slack = controller.compute_control(state)
        force_history.append(force)
        pred_history.append(X_pred)
        solve_times.append(solve_ms)
        slack_history.append(max_slack)

        state = plant.step(force)

    history = np.array(history)
    print(
        f"Avg solve: {np.mean(solve_times):.2f} ms | "
        f"Max: {np.max(solve_times):.2f} ms | "
        f"Budget: {mpc_cfg.dt * 1000:.0f} ms"
        f"Peak slack: {np.max(slack_history):.4f} m"
    )
    animate_results(history, pred_history, controller_physics, mpc_cfg, pokes)


def animate_results(history, pred_history, physics: PhysicsParams, mpc_cfg: MPCParams, pokes: dict):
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
    poke_text = ax.text(0.0, 0.95, '', color='crimson', fontsize=13, fontweight='bold', ha='center')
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
        
        active_poke = any(0 <= (i - p_frame) < 12 for p_frame in pokes)
        poke_text.set_text("DISTURBANCE POKE!" if active_poke else "")

        return cart_dot, pendulum_line, ghost_line
    
    ani = animation.FuncAnimation(
        fig, animate, frames=len(history), interval=mpc_cfg.dt * 1000, blit=False
    )
    plt.show()


if __name__ == "__main__":
    run_simulation()