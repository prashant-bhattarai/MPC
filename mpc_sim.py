import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
import matplotlib.animation as animation


M = 1.0 #mass_cart
m = 0.1 #mass_pendulum
l = 0.5 #dist_pend_center
g = 9.81 #gravity

state = np.array([0.0, 0.0, 0.1, 0.0])  # Cart Position x, Cart Velocity x_dot, Pendulum Angle theta, Pendulum Angular Velocity theta_dot


def get_derivatives( state, force):
    x, x_dot, theta, theta_dot = state
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    numerator = force + m * l * (theta_dot**2) * sin_theta - m * g * sin_theta * cos_theta
    denominator = M + m - m * (cos_theta**2)
    x_acc = numerator / denominator

    theta_acc = (g * sin_theta - x_acc * cos_theta) / l

    return np.array([x_dot, x_acc, theta_dot, theta_acc])

def step_rk4(state, force, dt=0.02):
    k1 = get_derivatives(state, force)
    k2 = get_derivatives(state + 0.5 * dt * k1, force)
    k3 = get_derivatives(state + 0.5 * dt * k2, force)
    k4 = get_derivatives(state + dt * k3, force)
    new_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return new_state

x_sym = ca.SX.sym('x')
x_dot_sym = ca.SX.sym('x_dot')
theta_sym = ca.SX.sym('theta')
theta_dot_sym = ca.SX.sym('theta_dot')
X_sym = ca.vertcat(x_sym, x_dot_sym, theta_sym, theta_dot_sym)

U_sym = ca.SX.sym('F')
dt_sym = ca.SX.sym('dt')

sin_t = ca.sin(theta_sym)
cos_t = ca.cos(theta_sym)
num_sym = U_sym + m * l * (theta_dot_sym**2) * sin_t - m * g * sin_t * cos_t
den_sym = M + m - m * (cos_t**2)
x_acc_sym = num_sym / den_sym
theta_acc_sym = (g * sin_t - x_acc_sym * cos_t) / l

X_dot_sym = ca.vertcat(x_dot_sym, x_acc_sym, theta_dot_sym, theta_acc_sym)
f_continuous = ca.Function('f_continuous', [X_sym, U_sym], [X_dot_sym])

k1_sym = f_continuous(X_sym, U_sym)
k2_sym = f_continuous(X_sym + 0.5 * dt_sym * k1_sym, U_sym)
k3_sym = f_continuous(X_sym + 0.5 * dt_sym * k2_sym, U_sym)
k4_sym = f_continuous(X_sym + dt_sym * k3_sym, U_sym)
X_next_sym = X_sym + (dt_sym / 6.0) * (k1_sym + 2*k2_sym + 2*k3_sym + k4_sym)

f_rk4 = ca.Function('f_rk4', [X_sym, U_sym, dt_sym], [X_next_sym])

N = 40          # Prediction horizon (40 steps * 0.02s = 0.8s lookahead)
dt = 0.02       # Time step (shared by simulator and MPC)
F_max = 10.0    # Max motor force (+/- 10 N)
x_max = 1.5     # Track limits (+/- 1.5 m)

Q = ca.DM(np.diag([10.0, 1.0, 100.0, 10.0]))
Q_N = ca.DM(np.diag([100.0, 10.0, 1000.0, 100.0]))  # Terminal cost (10x stricter)
R = ca.DM([[0.1]])

opti = ca.Opti()

X = opti.variable(4, N + 1)   # Predicted states: x_0 ... x_N
U = opti.variable(1, N)       # Planned forces:   u_0 ... u_{N-1}

X0 = opti.parameter(4)

cost = 0
opti.subject_to(X[:, 0] == X0)  # Constraint 1: Start where the robot actually is

for k in range(N):
    cost += X[:, k].T @ Q @ X[:, k] + U[:, k].T @ R @ U[:, k]
    opti.subject_to(X[:, k + 1] == f_rk4(X[:, k], U[:, k], dt))  # Constraint 2: Obey RK4

# Add Terminal Cost at step N
cost += X[:, N].T @ Q_N @ X[:, N]
opti.minimize(cost)

opti.subject_to(opti.bounded(-F_max, U, F_max))      # Constraint 3: Motor limits
opti.subject_to(opti.bounded(-x_max, X[0, :], x_max)) # Constraint 4: Track limits

p_opts = {'print_time': False}
s_opts = {'print_level': 0, 'sb': 'yes'}
opti.solver('ipopt', p_opts, s_opts)

time_limit = 5.0
steps = int(time_limit / dt)

history = []
force_history = []


for i in range(steps):
    history.append(state.copy())

    opti.set_value(X0, state)

    sol = opti.solve()
    X_sol = sol.value(X)
    U_sol = sol.value(U)

    force = float(U_sol[0])
    force_history.append(force)

    opti.set_initial(X, np.hstack([X_sol[:, 1:], X_sol[:, -1:]]))
    opti.set_initial(U, np.append(U_sol[1:], U_sol[-1]).reshape(1, -1))

    state = step_rk4(state, force, dt)

history = np.array(history)
force_history = np.array(force_history)

fig, ax = plt.subplots()
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_aspect('equal')
ax.grid()

track, = ax.plot([-2, 2], [0, 0], 'k-') 
cart_dot, = ax.plot([], [], 'bs', markersize=20) 
pendulum_line, = ax.plot([], [], 'r-', linewidth=3)

def animate(i):
    x = history[i, 0]
    theta = history[i, 2]

    cart_dot.set_data([x], [0])

    tip_x = x + l * np.sin(theta)
    tip_y = l * np.cos(theta)

    pendulum_line.set_data([x, tip_x], [0, tip_y])

    return cart_dot, pendulum_line


ani = animation.FuncAnimation(fig, animate, frames=steps, interval=dt*1000, blit=False)
plt.show()
