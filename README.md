# Nonlinear Model Predictive Control (NMPC) — Cart-Pole Swing-Up & Stabilization

A first-principles Nonlinear Model Predictive Controller built from scratch in Python using **CasADi** and **IPOPT**. The controller swings an underactuated inverted pendulum from the downward equilibrium ($\theta = \pi$) to the upright position ($\theta = 0$) and balances it while strictly respecting motor force limits and physical track boundaries.

![Nonlinear MPC Swing-Up with Predicted Horizon](assets/mpc_swingup.gif)
*Phase 2: Nonlinear swing-up from ($\theta = \pi$). The cyan dashed curve shows the controller's live 1.8 s predicted trajectory (ghost horizon), staying strictly inside the ($\pm 1.5\text{ m}$) track walls.*

---

## Open-Loop vs. Closed-Loop Comparison

| Passive Dynamics (No Control) | Phase 1: Upright Stabilization |
| :---: | :---: |
| ![Passive Fall](assets/mpc_fall.gif) | ![Phase 1 Balance](assets/mpc_stabilize.gif) |
| Pole falls freely under gravity (`F = 0 N`). | Stabilizes from an initial tilt while returning the cart to center. |

---

## How It Works

Rather than using a pre-built control toolbox or a linearized model, the full nonlinear control pipeline is implemented directly:

1. **First-Principles Dynamics:** Derived the coupled nonlinear equations of motion ($\ddot{x}, \ddot{\theta}$) for a cart-pole system using Newtonian mechanics.
2. **Plant vs. Internal Model Separation:**
   * **Simulated Plant (Reality):** Stepped forward in NumPy using fixed-step 4th-order Runge-Kutta (RK4) integration.
   * **Controller Model:** Rebuilt symbolically in CasADi (`ca.SX`) with an identical RK4 integrator so the solver can compute exact derivatives via automatic differentiation.
3. **Direct Multiple Shooting NMPC:** Formulated a finite-horizon Nonlinear Program (NLP) in `casadi.Opti` solved at every timestep with **IPOPT** (receding horizon):
   * **Swing-Up Objective:** Uses a periodic trigonometric angle cost ($1 - \cos\theta$) instead of $\theta^2$, allowing the pole to swing up cleanly in either direction without angle wrap-around penalties.
   * **Hard Constraints:** Enforces RK4 physics continuity across the horizon, motor force saturation ($|F| \le 15\text{ N}$), and cart-width-adjusted track bounds ($|x| \le 1.35\text{ m}$ inside $\pm 1.5\text{ m}$ walls).
   * **Warm-Starting:** Shifts each frame's optimal state and control trajectory forward by one step to initialize the next solve.

### First-Principles Derivation
![Hand-Derived Dynamics and NLP Formulation](assets/mpc_notes.pdf)

---

## Performance Snapshot (Phase 2 Swing-Up)

| Metric | Value |
| :--- | :--- |
| Prediction Horizon | 60 steps ($1.8\text{ s}$ at $dt = 0.03\text{ s}$) |
| Average Solve Time (Warm-Started) | **5.55 ms** |
| Max Solve Time (Frame 0 Cold Start) | **106.78 ms** |
| Real-Time Control Budget | 30.0 ms (33.3 Hz) |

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
pip install numpy matplotlib casadi

# 4. Run the simulation
python mpc_sim.py
```
---

## Project Status

Currently implemented as a self-contained simulation (mpc_sim.py) covering nonlinear stabilization and full swing-up with live horizon visualization. Active development continues on disturbance rejection, state estimation, and 3D physics integration.