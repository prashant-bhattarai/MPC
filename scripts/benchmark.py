import numpy as np
import matplotlib.pyplot as plt

from src.config import PhysicsParams, MPCParams
from src.plant import CartPolePlant
from src.controller import NonlinearMPC
from src.lqr_controller import LinearizedLQR


def run_trial(controller_type: str, init_state: np.ndarray, duration: float,
              physics: PhysicsParams, mpc_cfg: MPCParams, use_swingup_guess: bool = False):
    plant = CartPolePlant(physics, mpc_cfg.dt)
    state = plant.reset(init_state)

    if controller_type == "NMPC":
        ctrl = NonlinearMPC(physics, mpc_cfg)
        if use_swingup_guess:
            ctrl.initialize_guess(state)
        else:
            ctrl.opti.set_initial(ctrl.X, np.tile(state.reshape(4, 1), (1, mpc_cfg.N + 1)))
            ctrl.opti.set_initial(ctrl.U, 0.0)
            ctrl.opti.set_initial(ctrl.S, 0.0)
    else:
        ctrl = LinearizedLQR(physics, mpc_cfg)

    steps = int(duration / mpc_cfg.dt)
    states, forces, solve_times = [], [], []

    for _ in range(steps):
        states.append(state.copy())
        if controller_type == "NMPC":
            force, _, solve_ms, _ = ctrl.compute_control(state)
        else:
            force, solve_ms = ctrl.compute_control(state)

        forces.append(force)
        solve_times.append(solve_ms)
        state = plant.step(force)

    states = np.array(states)
    forces = np.array(forces)
    t = np.arange(steps) * mpc_cfg.dt

    angle_err = (states[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    final_balanced = bool(np.all(np.abs(angle_err[-20:]) < 0.08))
    peak_x = float(np.max(np.abs(states[:, 0])))
    wall_violated = peak_x > physics.x_max
    effort = float(np.sum(forces**2) * mpc_cfg.dt) 

    return {
        "t": t,
        "states": states,
        "angle_err": angle_err,
        "forces": forces,
        "balanced": final_balanced,
        "peak_x": peak_x,
        "wall_violated": wall_violated,
        "effort": effort,
        "avg_ms": float(np.mean(solve_times)),
    }


def main():
    physics = PhysicsParams()
    mpc_cfg = MPCParams()

    scenarios = [
        ("1. Small-Angle (14°)", np.array([0.0, 0.0, 0.25, 0.0]), 4.5, False),
        ("2. Near-Wall Recovery", np.array([1.05, 0.0, 0.45, 0.0]), 5.0, False),
        ("3. Full Swing-Up (180°)", np.array([0.0, 0.0, np.pi, 0.0]), 6.0, True),
    ]

    results = []
    print("\n" + "=" * 96)
    print(f"{'Scenario':<25} | {'Ctrl':<5} | {'Status':<8} | {'Peak |x| (m)':<12} | {'Wall':<6} | {'Effort (N²s)':<12} | {'Avg Solve'}")
    print("-" * 96)

    for name, init_state, dur, is_swingup in scenarios:
        res_lqr = run_trial("LQR", init_state, dur, physics, mpc_cfg, False)
        res_mpc = run_trial("NMPC", init_state, dur, physics, mpc_cfg, is_swingup)
        results.append((name, res_lqr, res_mpc))

        for label, r in [("LQR", res_lqr), ("NMPC", res_mpc)]:
            status = "PASS" if r["balanced"] else "FAIL"
            wall = "HIT!" if r["wall_violated"] else "OK"
            print(
                f"{name:<25} | {label:<5} | {status:<8} | {r['peak_x']:<12.3f} | "
                f"{wall:<6} | {r['effort']:<12.1f} | {r['avg_ms']:.3f} ms"
            )
        print("-" * 96)
    print("=" * 96 + "\n")

    plot_benchmark(results, physics, mpc_cfg)


def plot_benchmark(results, physics: PhysicsParams, mpc_cfg: MPCParams):
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), sharex='col')
    fig.suptitle("Phase 5 Benchmark: Nonlinear MPC vs. Linearized DLQR (Same Weights & Force Limits)", fontsize=14)

    for col, (name, res_lqr, res_mpc) in enumerate(results):
        # Row 0: Wrapped Pole Angle Error (0 = upright)
        ax = axes[0, col]
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.plot(res_lqr["t"], np.rad2deg(res_lqr["angle_err"]), 'r--', linewidth=1.6, label='LQR')
        ax.plot(res_mpc["t"], np.rad2deg(res_mpc["angle_err"]), 'b-', linewidth=2.0, label='NMPC')
        ax.axhline(0.0, color='k', linestyle=':', alpha=0.5)
        ax.set_ylim(-190, 190)
        if col == 0:
            ax.set_ylabel("Pole Angle Error (deg)")
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.35)

        # Row 1: Cart Position vs. Physical Track Walls (+/- 1.5m)
        ax = axes[1, col]
        ax.plot(res_lqr["t"], res_lqr["states"][:, 0], 'r--', linewidth=1.6, label='LQR')
        ax.plot(res_mpc["t"], res_mpc["states"][:, 0], 'b-', linewidth=2.0, label='NMPC')
        ax.axhline(physics.x_max, color='gray', linestyle='--', linewidth=1.2, label='Wall (±1.5m)')
        ax.axhline(-physics.x_max, color='gray', linestyle='--', linewidth=1.2)
        ax.set_ylim(-2.5, 2.5)
        if col == 0:
            ax.set_ylabel("Cart Position x (m)")
        if col == 1:
            ax.legend(loc='lower right')
        ax.grid(True, alpha=0.35)

        # Row 2: Motor Force vs. Saturation (+/- 15N)
        ax = axes[2, col]
        ax.plot(res_lqr["t"], res_lqr["forces"], 'r--', linewidth=1.4, alpha=0.85, label='LQR')
        ax.plot(res_mpc["t"], res_mpc["forces"], 'b-', linewidth=1.8, label='NMPC')
        ax.axhline(mpc_cfg.F_max, color='k', linestyle=':', alpha=0.5)
        ax.axhline(-mpc_cfg.F_max, color='k', linestyle=':', alpha=0.5)
        ax.set_ylim(-17, 17)
        ax.set_xlabel("Time (s)")
        if col == 0:
            ax.set_ylabel("Motor Force F (N)")
        ax.grid(True, alpha=0.35)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()