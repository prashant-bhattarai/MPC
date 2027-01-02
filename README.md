# Nonlinear Model Predictive Control (NMPC) — Cart-Pole Swing-Up, EKF & 3D MuJoCo

A first-principles **Nonlinear Model Predictive Controller (NMPC)** built from scratch in Python using **CasADi**, **IPOPT**, and **MuJoCo**. The system swings an underactuated inverted pendulum from the downward equilibrium ($\theta = \pi$) to upright ($\theta = 0$), rejects live 3D physical disturbances, estimates hidden velocities from noisy position-only encoders via an **Extended Kalman Filter (EKF)**, and benchmarks directly against a linearized **Discrete-Time LQR**.

![3D MuJoCo Blindfolded NMPC + EKF with Interactive Cursor Pokes](assets/mujoco_ekf.gif)
*Real-time 3D MuJoCo simulation running blindfolded (noisy position-only encoders + EKF) with a live 1.8 s predicted ghost horizon (cyan) and tangible hover-to-poke cursor disturbances.*

---

## Key Capabilities & Architecture

The codebase strictly separates **"Reality" (Plant)** from **"The Brain" (Controller & Estimator)** so the exact same NMPC seamlessly drives both a 2D NumPy simulator and a 500 Hz 3D MuJoCo rigid-body engine:

1. **First-Principles Nonlinear Dynamics:** Derived coupled cart-pole equations of motion ($\ddot{x}, \ddot{\theta}$) and discretized them with 4th-order Runge-Kutta (RK4) in both NumPy (plant) and CasADi symbolic graphs (controller/EKF) for exact Automatic Differentiation.
2. **Direct Multiple-Shooting NMPC (`controller.py`):**
   * **Periodic Swing-Up Cost:** Uses $1 - \cos\theta$ instead of $\theta^2$ so the pole can swing up in either direction without wrap-around penalties at $\pm 2\pi$.
   * **Soft Track Constraints:** Uses non-negative slack variables ($s_k \ge 0$) with linear + quadratic penalties on cart-width-adjusted rail limits ($|x| \le 1.35\text{ m}$ inside $\pm 1.5\text{ m}$ walls) to prevent solver infeasibility crashes during heavy pokes, while keeping motor force hard-constrained ($|F| \le 15\text{ N}$).
   * **Warm-Starting:** Shifts each frame's optimal trajectory forward by one step, cutting solve latency from ~100 ms (cold start) to **~6–10 ms** against a 30 ms real-time budget.
3. **Extended Kalman Filter (`estimator.py`):** Fuses noisy position-only measurements ($x, \theta$ with $\sigma_x = 1\text{ cm}, \sigma_\theta = 0.02\text{ rad}$) with nonlinear RK4 predictions and exact CasADi Jacobians ($F_k = \partial f_{\text{rk4}} / \partial \mathbf{x}$) using Joseph-form covariance updates to reconstruct unmeasured velocities ($\dot{x}, \dot{\theta}$).
4. **Interactive 3D MuJoCo Environment (`run_mujoco.py`):** Decouples 500 Hz RK4 physics, 33.3 Hz NMPC+EKF control, and native VSync OpenGL rendering, with a raycasted 3D mocap cursor sphere for live physical poking.

---

## Development Progression (2D Validation)

| Passive Dynamics (`F = 0 N`) | Phase 1: Upright Stabilization |
| :---: | :---: |
| ![Passive Fall](assets/mpc_fall.gif) | ![Upright Stabilization](assets/mpc_stabilizer.gif) |
| **Phase 2: Nonlinear Swing-Up + Ghost Horizon** | **Phase 3: Model Mismatch & Mid-Air Pokes** |
| ![Nonlinear Swing-Up](assets/mpc_swingup.gif) | ![Impulse Disturbance Rejection](assets/impulse_disturbance.gif) |

---

## Output-Feedback State Estimation (EKF in 3D MuJoCo)

While running blindfolded in MuJoCo (position-only encoders corrupted by Gaussian noise + unmodeled 3D rigid-body inertia, damping, and live mouse pokes), the EKF reconstructs hidden velocities cleanly without the noise amplification of naive finite differences:

![Live 3D MuJoCo EKF Diagnostics](assets/mujoco_ekf.png)

| Metric (Live 3D MuJoCo + EKF Run) | Value |
| :--- | :--- |
| Average NMPC Solve Time | **10.03 ms** (3× faster than 30 ms budget) |
| Cart Position RMSE ($x$, sensor $\sigma = 0.0100\text{ m}$) | **0.0095 m** |
| Pole Angle RMSE ($\theta$, sensor $\sigma = 0.0200\text{ rad}$) | **0.0199 rad** |
| Hidden Cart Velocity RMSE ($\dot{x}$, unmeasured) | **0.4280 m/s** |
| Hidden Angular Velocity RMSE ($\dot{\theta}$, unmeasured) | **0.7536 rad/s** |

---

## Benchmark: NMPC vs. Linearized DLQR

Both controllers were benchmarked on the identical plant with matched weights ($1 - \cos\theta \approx \frac{1}{2}\theta^2$ near upright), timestep (`dt = 0.03 s`), and motor saturation (`±15 N`):

![NMPC vs Linearized DLQR Benchmark](assets/nmpc_vs_lqr.png)

| Scenario | Controller | Status | Peak $\|x\|$ (m) | Track Wall ($\pm 1.5\text{ m}$) | Effort ($\text{N}^2\text{s}$) | Avg Solve |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Small-Angle ($14^\circ$)** | DLQR | PASS | 0.367 | OK | 9.5 | **0.003 ms** |
| **1. Small-Angle ($14^\circ$)** | NMPC | PASS | 0.374 | OK | 9.3 | 6.149 ms |
| **2. Near-Wall ($1.05\text{ m}, 26^\circ$)** | DLQR | PASS | 1.746 | HIT | 38.6 | **0.004 ms** |
| **2. Near-Wall ($1.05\text{ m}, 26^\circ$)** | NMPC | PASS | 1.690 | Soft Flex | 149.9 | 8.853 ms |
| **3. Full Swing-Up ($180^\circ$)** | DLQR | **FAIL** | 19.365 | HIT | 1322.5 | 0.003 ms |
| **3. Full Swing-Up ($180^\circ$)** | NMPC | **PASS** | **1.350** | **OK** | **179.2** | 7.002 ms |

* **Takeaway:** Near upright, DLQR matches NMPC's trajectory while running ~2,000× faster. Near constraints or far from equilibrium ($\theta = \pi$), linearization breaks down and LQR diverges, whereas NMPC swings up and respects track limits in a single unified formulation.

---

## Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install numpy scipy matplotlib casadi mujoco glfw
```
--- 

## Run Demons
```bash 
# Interactive 3D MuJoCo viewer (NMPC + EKF + Hover-to-Poke Cursor)
python run_mujoco.py

# Head-to-head NMPC vs. Linearized DLQR benchmark
python benchmark.py

# 2D Output-feedback NMPC + EKF diagnostic plots
python run_ekf.py

# 2D Matplotlib animation with plant-model mismatch & mid-air pokes
python main.py

``` 
---