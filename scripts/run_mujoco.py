import time
import numpy as np
import mujoco
import glfw

from src.config import PhysicsParams, MPCParams, EKFParams
from src.controller import NonlinearMPC
from src.mujoco_plant import MuJoCoCartPolePlant
from src.estimator import ExtendedKalmanFilter
from scripts.run_ekf import plot_ekf_diagnostics

USE_EKF = True      
PLOT_ON_EXIT = True  
def screen_to_plane_y0(mx, my, win_w, win_h, cam, fovy_deg):
    #Raycast a 2D mouse pixel onto the 3D plane y = 0 (where the cart-pole lives).
    if win_w <= 0 or win_h <= 0:
        return None

    az = np.deg2rad(cam.azimuth)
    el = np.deg2rad(cam.elevation)

    # Camera orthonormal basis vectors (MuJoCo spherical camera convention)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    cam_pos = cam.lookat - cam.distance * forward

    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # Convert mouse pixel to Normalized Device Coordinates in [-1, 1]
    ndc_x = (2.0 * mx / win_w) - 1.0
    ndc_y = 1.0 - (2.0 * my / win_h)

    tan_half = np.tan(np.deg2rad(fovy_deg) / 2.0)
    aspect = win_w / win_h

    ray_dir = forward + (ndc_x * aspect * tan_half) * right + (ndc_y * tan_half) * up
    ray_dir /= np.linalg.norm(ray_dir)

    # Intersect ray P(t) = cam_pos + t * ray_dir with the y = 0 plane
    if abs(ray_dir[1]) < 1e-6:
        return None
    t = -cam_pos[1] / ray_dir[1]
    if t <= 0:
        return None

    hit = cam_pos + t * ray_dir
    return np.array([hit[0], 0.0, hit[2]])


def add_ghost_horizon(scn, X_pred: np.ndarray, l: float, rail_z: float) -> None:
    #Append cyan 3D prediction spheres directly into the rendered MuJoCo scene
    for k in range(0, X_pred.shape[1], 3):
        if scn.ngeom >= scn.maxgeom:
            break
        tip_x = float(X_pred[0, k] + l * np.sin(X_pred[2, k]))
        tip_z = float(rail_z + l * np.cos(X_pred[2, k]))

        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.013, 0, 0],
            pos=[tip_x, 0.0, tip_z],
            mat=np.eye(3).flatten(),
            rgba=[0.0, 0.9, 1.0, 0.75],
        )
        scn.ngeom += 1


def main():
    rng = np.random.default_rng(42)

    physics = PhysicsParams()
    mpc_cfg = MPCParams()
    ekf_cfg = EKFParams()

    plant = MuJoCoCartPolePlant("models/cartpole.xml", mpc_cfg.dt)
    controller = NonlinearMPC(physics, mpc_cfg)
    ekf = ExtendedKalmanFilter(physics, ekf_cfg, mpc_cfg.dt)

    init_state = np.array([0.0, 0.0, np.pi, 0.0])
    plant.reset(init_state)
    ekf.reset(init_state)
    controller.initialize_guess(init_state)

    # --- Initialize GLFW Window & Native MuJoCo OpenGL Renderer ---
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW.")
    title = "NMPC + EKF Cart-Pole — MuJoCo 3D" if USE_EKF else "NMPC Cart-Pole — MuJoCo 3D"
    window = glfw.create_window(1280, 720, title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)  # VSync: matches your monitor's native refresh rate smoothly

    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultCamera(cam)
    mujoco.mjv_defaultOption(opt)
    cam.lookat[:] = [0.0, 0.0, 0.7]
    cam.distance = 3.2
    cam.azimuth = 90.0
    cam.elevation = -10.0

    scn = mujoco.MjvScene(plant.model, maxgeom=1000)
    ctx = mujoco.MjrContext(plant.model, mujoco.mjtFontScale.mjFONTSCALE_150)

    # --- Mouse State (Hover = Tangible Poke | Right-Drag = Orbit | Scroll = Zoom) ---
    mouse_state = {
        "in_window": False,
        "right_down": False,
        "last_x": 0.0,
        "last_y": 0.0,
        "target_pos": np.array([0.0, -5.0, 0.0]),
    }
    cursor_smooth = np.array([0.0, -5.0, 0.0])

    def cursor_enter_cb(win, entered):
        mouse_state["in_window"] = bool(entered)
        if not entered:
            mouse_state["target_pos"] = np.array([0.0, -5.0, 0.0])

    def mouse_button_cb(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_RIGHT:
            mouse_state["right_down"] = (action == glfw.PRESS)

    def cursor_pos_cb(win, mx, my):
        dx = mx - mouse_state["last_x"]
        dy = my - mouse_state["last_y"]
        mouse_state["last_x"], mouse_state["last_y"] = mx, my
        win_w, win_h = glfw.get_window_size(win)

        if mouse_state["right_down"]:
            mujoco.mjv_moveCamera(
                plant.model, mujoco.mjtMouse.mjMOUSE_ROTATE_V,
                dx / win_h, dy / win_h, scn, cam
            )
            return

        if mouse_state["in_window"]:
            hit = screen_to_plane_y0(mx, my, win_w, win_h, cam, plant.model.vis.global_.fovy)
            if hit is not None:
                mouse_state["target_pos"] = hit

    def scroll_cb(win, xoffset, yoffset):
        mujoco.mjv_moveCamera(
            plant.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * yoffset, scn, cam
        )

    glfw.set_cursor_enter_callback(window, cursor_enter_cb)
    glfw.set_mouse_button_callback(window, mouse_button_cb)
    glfw.set_cursor_pos_callback(window, cursor_pos_cb)
    glfw.set_scroll_callback(window, scroll_cb)

    true_hist, est_hist, meas_hist, solve_times = [], [], [], []

    def control_tick():
        true_state = plant.get_state()

        # Simulate noisy position-only encoders 
        z = np.array([
            true_state[0] + rng.normal(0.0, ekf_cfg.sigma_x),
            true_state[2] + rng.normal(0.0, ekf_cfg.sigma_theta),
        ])

        ctrl_state = ekf.update(z) if USE_EKF else true_state
        force, X_pred, solve_ms, _ = controller.compute_control(ctrl_state)

        true_hist.append(true_state.copy())
        est_hist.append(ctrl_state.copy())
        meas_hist.append(z.copy())
        solve_times.append(solve_ms)

        plant.data.ctrl[0] = force
        if USE_EKF:
            ekf.predict(force)

        return X_pred

    # Frame 0 cold start before entering the real-time loop
    X_pred = control_tick()

    sim_dt = plant.model.opt.timestep
    mpc_substeps = plant.substeps
    substep_count = 0

    last_wall = time.perf_counter()
    accumulator = 0.0

    mode_label = "BLINDFOLDED (EKF)" if USE_EKF else "FULL STATE"
    print(f"Running in {mode_label} mode! Hover into the pole to poke it. Close window to view EKF plots.")

    while not glfw.window_should_close(window):
        now = time.perf_counter()
        # Clamp frame delta so dragging the window never causes a physics spiral
        accumulator += min(now - last_wall, 0.05)
        last_wall = now

        while accumulator >= sim_dt:
            if mouse_state["in_window"] and not mouse_state["right_down"]:
                if cursor_smooth[1] < -1.0:  
                    cursor_smooth = mouse_state["target_pos"].copy()
                else:
                    cursor_smooth += 0.25 * (mouse_state["target_pos"] - cursor_smooth)
            else:
                cursor_smooth = np.array([0.0, -5.0, 0.0])

            plant.data.mocap_pos[0] = cursor_smooth
            mujoco.mj_step(plant.model, plant.data)
            accumulator -= sim_dt
            substep_count += 1

            # Trigger 33.3 Hz EKF + NMPC tick every 15 physics steps
            if substep_count >= mpc_substeps:
                substep_count = 0
                X_pred = control_tick()

        # Render at full native monitor FPS
        fb_w, fb_h = glfw.get_framebuffer_size(window)
        viewport = mujoco.MjrRect(0, 0, fb_w, fb_h)
        mujoco.mjv_updateScene(
            plant.model, plant.data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn
        )
        add_ghost_horizon(scn, X_pred, physics.l, plant.rail_z)
        mujoco.mjr_render(viewport, scn, ctx)

        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()

    true_arr = np.array(true_hist)
    est_arr = np.array(est_hist)
    meas_arr = np.array(meas_hist)

    print(f"Avg solve: {np.mean(solve_times):.2f} ms | Max: {np.max(solve_times):.2f} ms")
    if USE_EKF and len(true_arr) > 0:
        rmse = np.sqrt(np.mean((true_arr - est_arr) ** 2, axis=0))
        print(
            f"MuJoCo EKF RMSE -> x: {rmse[0]:.4f} m | x_dot: {rmse[1]:.4f} m/s | "
            f"theta: {rmse[2]:.4f} rad | theta_dot: {rmse[3]:.4f} rad/s"
        )

    if PLOT_ON_EXIT and len(true_arr) > 2:
        t = np.arange(len(true_arr)) * mpc_cfg.dt
        plot_ekf_diagnostics(t, true_arr, est_arr, meas_arr, mpc_cfg.dt)

if __name__ == "__main__":
    main()