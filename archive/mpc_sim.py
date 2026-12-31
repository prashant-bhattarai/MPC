import numpy as np
import casadi as ca
import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation


M = 1.0 #mass_cart
m = 0.1 #mass_pendulum
l = 0.5 #dist_pend_center
g = 9.81 #gravity

state = np.array([0.0, 0.0, np.pi, 0.0])  # Cart Position x, Cart Velocity x_dot, Pendulum Angle theta, Pendulum Angular Velocity theta_dot


def get_derivatives( state, force):
    x, x_dot, theta, theta_dot = state
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    numerator = force + m * l * (theta_dot**2) * sin_theta - m * g * sin_theta * cos_theta
    denominator = M + m - m * (cos_theta**2)
    x_acc = numerator / denominator

    theta_acc = (g * sin_theta - x_acc * cos_theta) / l

    return np.array([x_dot, x_acc, theta_dot, theta_acc])

#Runge-Kutta Method (RK4)
def step_rk4(state, force, dt=0.02):
    k1 = get_derivatives(state, force)
    k2 = get_derivatives(state + 0.5 * dt * k1, force)
    k3 = get_derivatives(state + 0.5 * dt * k2, force)
    k4 = get_derivatives(state + dt * k3, force)
    new_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return new_state

#CONTROLLER'S INTERNAL MODEL (CasADi Symbolic Physics + RK4)
#it uses symbollic term instead of variable so that it can compute exact derivatives. 

x_sym = ca.SX.sym('x')
x_dot_sym = ca.SX.sym('x_dot')
theta_sym = ca.SX.sym('theta')
theta_dot_sym = ca.SX.sym('theta_dot')
X_sym = ca.vertcat(x_sym, x_dot_sym, theta_sym, theta_dot_sym)

U_sym = ca.SX.sym('F')      # 1x1 motor force input
dt_sym = ca.SX.sym('dt')        # Time step symbol

# Continuous nonlinear dynamics: X_dot = f(X, U)
sin_t = ca.sin(theta_sym)
cos_t = ca.cos(theta_sym)
num_sym = U_sym + m * l * (theta_dot_sym**2) * sin_t - m * g * sin_t * cos_t
den_sym = M + m - m * (cos_t**2)
x_acc_sym = num_sym / den_sym
theta_acc_sym = (g * sin_t - x_acc_sym * cos_t) / l

X_dot_sym = ca.vertcat(x_dot_sym, x_acc_sym, theta_dot_sym, theta_acc_sym)
f_continuous = ca.Function('f_continuous', [X_sym, U_sym], [X_dot_sym])

## Discrete MPC via RK4:
k1_sym = f_continuous(X_sym, U_sym)
k2_sym = f_continuous(X_sym + 0.5 * dt_sym * k1_sym, U_sym)
k3_sym = f_continuous(X_sym + 0.5 * dt_sym * k2_sym, U_sym)
k4_sym = f_continuous(X_sym + dt_sym * k3_sym, U_sym)
X_next_sym = X_sym + (dt_sym / 6.0) * (k1_sym + 2*k2_sym + 2*k3_sym + k4_sym)

f_rk4 = ca.Function('f_rk4', [X_sym, U_sym, dt_sym], [X_next_sym])

N = 60          # Prediction horizon (60 steps * 0.03s = 1.8s lookahead) > than swing period.
dt = 0.03       # Time step 
F_max = 15.0    # Motor force limit: (+/- 15 N)
x_max = 1.5     # Track position limit: (+/- 1.5 m)
cart_half_width = 0.15  # Half-width of the cart body (0.3 m total width)
x_limit = x_max - cart_half_width  # Max center position (+/- 1.35 m)

# Stage weights: light on x and theta_dot so the cart is free to pump momentum
w_x, w_xdot, w_theta, w_thetadot = 1.0, 0.5, 100.0, 1.0
w_u = 0.05      

# Terminal weights: strict at the end of the horizon (be upright, stopped, centered)
wn_x, wn_xdot, wn_theta, wn_thetadot = 20.0, 10.0, 500.0, 50.0

opti = ca.Opti()        #it is solver

X = opti.variable(4, N + 1)   # Unknowns - Predicted states: x_0 ... x_N
U = opti.variable(1, N)       # Unknowns - Planned forces:   u_0 ... u_{N-1}

X0 = opti.parameter(4)        # Live sensor input (current state)

#Direct Multiple Shooting physics constraints
cost = 0
opti.subject_to(X[:, 0] == X0)  # Start where the robot actually is

for k in range(N):
    # Trigonometric angle cost (1 - cos(theta)) works at 0, +2pi, and -2pi because quadration would give cost to 2pi which is upright. 
    cost += (
        w_x * X[0, k]**2
        + w_xdot * X[1, k]**2
        + w_theta * (1 - ca.cos(X[2, k]))
        + w_thetadot * X[3, k]**2
        + w_u * U[0, k]**2
    )
    opti.subject_to(X[:, k + 1] == f_rk4(X[:, k], U[:, k], dt))     # Must Follow RK4

cost += (
    wn_x * X[0, N]**2
    + wn_xdot * X[1, N]**2
    + wn_theta * (1 - ca.cos(X[2, N]))
    + wn_thetadot * X[3, N]**2
)
opti.minimize(cost)

opti.subject_to(opti.bounded(-F_max, U, F_max))         # Motor limits
opti.subject_to(opti.bounded(-x_limit, X[0, :], x_limit))   # Track limits

#Prevents Output logs prints 
p_opts = {'print_time': False}
s_opts = {
    'print_level': 0,
    'sb': 'yes',
    'max_iter': 300,
    'mu_strategy': 'adaptive',
    'tol': 1e-4,
    'acceptable_tol': 1e-2,
    'acceptable_iter': 5,
}
opti.solver('ipopt', p_opts, s_opts)


#CLOSED-LOOP SIMULATION code starts:
time_limit = 6.0
steps = int(time_limit / dt)

history = []
force_history = []
pred_history = []   # Stores the full predicted future X_sol at every frame
solve_times = []    # Stores solver compute time (ms) per frame

# Generate a physically valid Frame-0 guess by simulating a brief initial push
X_guess = np.zeros((4, N + 1))
U_guess = np.zeros((1, N))
U_guess[0, :15] = 2.0       # Gentle 0.45s push to break symmetry off theta = pi
X_guess[:, 0] = state
for k in range(N):
    X_guess[:, k + 1] = step_rk4(X_guess[:, k], float(U_guess[0, k]), dt)

opti.set_initial(X, X_guess)
opti.set_initial(U, U_guess)

for i in range(steps):
    history.append(state.copy())

    opti.set_value(X0, state)       ## Update solver with current state (plugs it into X0 so first column of X is now X0) and solve for optimal 0.8s plan
    t_start = time.perf_counter()
    try:
        sol = opti.solve()
        X_sol = sol.value(X)        #X_sol comes back as a 4 × 41 table showing the cart moving position
        U_sol = sol.value(U)        #U_sol comes back as a 40-step force plan
    except RuntimeError as e:
        print(f"Solver warning at frame {i} (t={i*dt:.2f}s): {e}")
        X_sol = opti.debug.value(X)
        U_sol = opti.debug.value(U)

    solve_times.append((time.perf_counter() - t_start) * 1000.0)

    pred_history.append(X_sol.copy())
    force = float(U_sol[0])     #VIMP- apply only the first force, because after 0.02s we solve again making it closed loop as it encompasses external disturbance again. (Receding horizon)
    force_history.append(force)

    #shift this frame's plan left by 1 step as next frame's initial guess of X and U
    opti.set_initial(X, np.hstack([X_sol[:, 1:], X_sol[:, -1:]]))
    opti.set_initial(U, np.append(U_sol[1:], U_sol[-1]).reshape(1, -1))

    state = step_rk4(state, force, dt)

history = np.array(history)
force_history = np.array(force_history)
print(f"Avg solve time: {np.mean(solve_times):.2f} ms | Max: {np.max(solve_times):.2f} ms | Budget: {dt*1000:.0f} ms")

fig, ax = plt.subplots()
ax.set_xlim(-2.0, 2.0)
ax.set_ylim(-1.2, 1.2)
ax.set_aspect('equal')
ax.grid()
ax.set_title("Nonlinear MPC Pendulum Swing-Up")

ax.plot([-2.0, 2.0], [0, 0], 'k-')
ax.axvline(-x_max, color='gray', linestyle='--', linewidth=1.5, label='Track Limit')
ax.axvline(x_max, color='gray', linestyle='--', linewidth=1.5)

ghost_line, = ax.plot([], [], 'c--', linewidth=2, alpha=0.8, label='MPC Plan (1.8s)')
cart_dot, = ax.plot([], [], 'bs', markersize=18)
pendulum_line, = ax.plot([], [], 'r-', linewidth=3)
ax.legend(loc='upper right')

def animate(i):
    x = history[i, 0]
    theta = history[i, 2]

    cart_dot.set_data([x], [0])
    pendulum_line.set_data([x, x + l * np.sin(theta)], [0, l * np.cos(theta)])

    # Compute the predicted future (x_tip, y_tip) across all N+1 horizon steps
    pred = pred_history[i]
    ghost_x = pred[0, :] + l * np.sin(pred[2, :])
    ghost_y = l * np.cos(pred[2, :])
    ghost_line.set_data(ghost_x, ghost_y)

    return cart_dot, pendulum_line, ghost_line

ani = animation.FuncAnimation(fig, animate, frames=steps, interval=dt*1000, blit=False)
plt.show()
