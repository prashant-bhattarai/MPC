import time
import numpy as np
import mujoco
import mujoco.viewer

from config import PhysicsParams, MPCParams
from controller import NonlinearMPC
from mujoco_plant import MuJoCoCartPolePlant


def draw_ghost_horizon(viewer, X_pred: np.ndarray, l: float, rail_z: float) -> None:
    viewer.user_scn.ngeom = 0
    # Plot every 3rd horizon step to keep the arc clean and readable
    for k in range(0, X_pred.shape[1], 3):
        if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
            break
        tip_x = float(X_pred[0, k] + l * np.sin(X_pred[2, k]))
        tip_z = float(rail_z + l * np.cos(X_pred[2, k]))

        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[viewer.user_scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.014, 0, 0],
            pos=[tip_x, 0.0, tip_z],
            mat=np.eye(3).flatten(),
            rgba=[0.0, 0.9, 1.0, 0.75],
        )
        viewer.user_scn.ngeom += 1


def main():
    physics = PhysicsParams()
    mpc_cfg = MPCParams()

    plant = MuJoCoCartPolePlant("cartpole.xml", mpc_cfg.dt)
    controller = NonlinearMPC(physics, mpc_cfg)

    # Start hanging straight down 
    state = plant.reset(np.array([0.0, 0.0, np.pi, 0.0]))
    controller.initialize_guess(state)

    solve_times = []
    print("MuJoCo viewer launching...")
    print("Tip: Double-click the yellow bob, then hold Ctrl + Right-Drag to poke it!")

    with mujoco.viewer.launch_passive(plant.model, plant.data) as viewer:
        # Position camera directly in front of the track
        viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -10.0

        while viewer.is_running():
            loop_start = time.perf_counter()

            # 1. Read live state 
            state = plant.get_state()

            # 2. Solve NMPC using the exact same controller.py
            force, X_pred, solve_ms, _ = controller.compute_control(state)
            solve_times.append(solve_ms)

            # 3. Step 3D MuJoCo physics forward by 0.03s (15 x 0.002s substeps)
            plant.step(force)

            # 4. Draw 3D cyan predicted horizon & refresh viewer
            draw_ghost_horizon(viewer, X_pred, physics.l, plant.rail_z)
            viewer.sync()

            # 5. Pace loop to real-time (1.0x speed)
            elapsed = time.perf_counter() - loop_start
            if elapsed < mpc_cfg.dt:
                time.sleep(mpc_cfg.dt - elapsed)

    if solve_times:
        print(
            f"Session closed | Avg solve: {np.mean(solve_times):.2f} ms | "
            f"Max: {np.max(solve_times):.2f} ms"
        )


if __name__ == "__main__":
    main()