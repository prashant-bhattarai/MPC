import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
import matplotlib.animation as animation

M = 1.0 #mass_cart
m = 0.1 #mass_pendulum
l = 0.5 #dist_pend_center
g = 9.81 #gravity

state = np.array([0.0, 0.0, 0.1, 0.0])  # Cart Position x, Cart Velocity x_dot, Pendulum Angle theta, Pendulum Angular Velocity theta_dot

x_sym = ca.SX.sym('x')
x_dot_sym = ca.SX.sym('x_dot')
theta_sym = ca.SX.sym('theta')
theta_dot_sym = ca.SX.sym('theta_dot')

X = ca.vertcat(x_sym, x_dot_sym, theta_sym, theta_dot_sym)

U = ca.SX.sym('F')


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

time_limit = 5.0
dt = 0.02
steps = int(time_limit / dt)

history = []

for i in range(steps):
    history.append(state.copy())
    force = 0.0
    state = step_rk4(state, force, dt)

history = np.array(history)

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


ani = animation.FuncAnimation(fig, animate, frames=steps, interval=dt*1000, blit=True)
plt.show()


