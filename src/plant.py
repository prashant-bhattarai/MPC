import numpy as np
from src.config import PhysicsParams

#Simulated 'Reality' for the nonlinear cart-pole using NumPy + RK4.

class CartPolePlant:

    def __init__(self, params: PhysicsParams, dt: float):
        self.p = params
        self.dt = dt
        self.state = np.zeros(4)

    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        self.state = np.array(initial_state, dtype=float).copy()        #Set the plant to a starting state
        return self.state.copy()

    #Simulate a sudden external poke
    def apply_impulse(self, delta_theta_dot: float = 0.0, delta_x_dot: float = 0.0) -> np.ndarray:
        self.state[1] += delta_x_dot
        self.state[3] += delta_theta_dot
        return self.state.copy()

    def get_derivatives(self, state: np.ndarray, force: float) -> np.ndarray:
        x, x_dot, theta, theta_dot = state
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        f_eff = force - self.p.b_x * x_dot

        num = (
            f_eff
            + self.p.m * self.p.l * (theta_dot**2) * sin_t
            - self.p.m * self.p.g * sin_t * cos_t
            + (self.p.b_theta / self.p.l) * theta_dot * cos_t
        )
        den = self.p.M + self.p.m - self.p.m * (cos_t**2)
        x_acc = num / den
        theta_acc = (self.p.g * sin_t - x_acc * cos_t - (self.p.b_theta / (self.p.m * self.p.l)) * theta_dot) / self.p.l

        return np.array([x_dot, x_acc, theta_dot, theta_acc])

    def step(self, force: float) -> np.ndarray:
        s = self.state
        dt = self.dt

        k1 = self.get_derivatives(s, force)
        k2 = self.get_derivatives(s + 0.5 * dt * k1, force)
        k3 = self.get_derivatives(s + 0.5 * dt * k2, force)
        k4 = self.get_derivatives(s + dt * k3, force)

        self.state = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.state.copy()