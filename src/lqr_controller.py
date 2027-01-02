import time
import numpy as np
from scipy.linalg import expm, solve_discrete_are
from src.config import PhysicsParams, MPCParams


class LinearizedLQR:
    def __init__(self, physics: PhysicsParams, mpc: MPCParams):
        self.p = physics
        self.c = mpc

        M, m, l, g = physics.M, physics.m, physics.l, physics.g
        A = np.array([
            [0.0, 1.0, 0.0,               0.0],
            [0.0, 0.0, -(m * g) / M,      0.0],
            [0.0, 0.0, 0.0,               1.0],
            [0.0, 0.0, ((M + m) * g) / (M * l), 0.0],
        ])
        B = np.array([
            [0.0],
            [1.0 / M],
            [0.0],
            [-1.0 / (M * l)],
        ])

        n, m_in = A.shape[0], B.shape[1]
        M_aug = np.zeros((n + m_in, n + m_in))
        M_aug[:n, :n] = A * mpc.dt
        M_aug[:n, n:] = B * mpc.dt
        E = expm(M_aug)
        self.A_d = E[:n, :n]
        self.B_d = E[:n, n:]

        Q = np.diag([mpc.w_x, mpc.w_xdot, 0.5 * mpc.w_theta, mpc.w_thetadot])
        R = np.array([[mpc.w_u]])

        P = solve_discrete_are(self.A_d, self.B_d, Q, R)
        self.K = np.linalg.inv(R + self.B_d.T @ P @ self.B_d) @ (self.B_d.T @ P @ self.A_d)

    def compute_control(self, state: np.ndarray):
        t_start = time.perf_counter()

        x_err = state.copy()
        x_err[2] = (x_err[2] + np.pi) % (2.0 * np.pi) - np.pi

        u_raw = float(-(self.K @ x_err).item())
        force = float(np.clip(u_raw, -self.c.F_max, self.c.F_max))

        solve_ms = (time.perf_counter() - t_start) * 1000.0
        return force, solve_ms