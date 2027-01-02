import time
import numpy as np
import casadi as ca
from src.config import PhysicsParams, MPCParams

#Direct Multiple-Shooting Nonlinear MPC using CasADi

class NonlinearMPC:

    def __init__(self, physics: PhysicsParams, mpc: MPCParams):
        self.p = physics
        self.c = mpc

        self.f_rk4 = self._build_dynamics()
        self._build_optimizer()

    def _build_dynamics(self) -> ca.Function:
        x_s = ca.SX.sym('x')
        xdot_s = ca.SX.sym('x_dot')
        th_s = ca.SX.sym('theta')
        thdot_s = ca.SX.sym('theta_dot')
        X_s = ca.vertcat(x_s, xdot_s, th_s, thdot_s)

        U_s = ca.SX.sym('F')
        dt_s = ca.SX.sym('dt')

        sin_t, cos_t = ca.sin(th_s), ca.cos(th_s)
        num = U_s + self.p.m * self.p.l * (thdot_s**2) * sin_t - self.p.m * self.p.g * sin_t * cos_t
        den = self.p.M + self.p.m - self.p.m * (cos_t**2)
        x_acc = num / den
        th_acc = (self.p.g * sin_t - x_acc * cos_t) / self.p.l

        X_dot = ca.vertcat(xdot_s, x_acc, thdot_s, th_acc)
        f_cont = ca.Function('f_cont', [X_s, U_s], [X_dot])

        k1 = f_cont(X_s, U_s)
        k2 = f_cont(X_s + 0.5 * dt_s * k1, U_s)
        k3 = f_cont(X_s + 0.5 * dt_s * k2, U_s)
        k4 = f_cont(X_s + dt_s * k3, U_s)
        X_next = X_s + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        return ca.Function('f_rk4', [X_s, U_s, dt_s], [X_next])

    def _build_optimizer(self) -> None:
        N = self.c.N
        dt = self.c.dt

        self.opti = ca.Opti()
        self.X = self.opti.variable(4, N + 1)
        self.U = self.opti.variable(1, N)
        self.S = self.opti.variable(1, N + 1)
        self.X0 = self.opti.parameter(4)

        cost = 0
        self.opti.subject_to(self.X[:, 0] == self.X0)

        for k in range(N):
            cost += (
                self.c.w_x * self.X[0, k]**2
                + self.c.w_xdot * self.X[1, k]**2
                + self.c.w_theta * (1 - ca.cos(self.X[2, k]))
                + self.c.w_thetadot * self.X[3, k]**2
                + self.c.w_u * self.U[0, k]**2
                + self.c.w_slack_lin * self.S[0, k]
                + self.c.w_slack_quad * self.S[0, k]**2
            )
            self.opti.subject_to(
                self.X[:, k + 1] == self.f_rk4(self.X[:, k], self.U[:, k], dt)
            )

        # Terminal cost at step N
        cost += (
            self.c.wn_x * self.X[0, N]**2
            + self.c.wn_xdot * self.X[1, N]**2
            + self.c.wn_theta * (1 - ca.cos(self.X[2, N]))
            + self.c.wn_thetadot * self.X[3, N]**2
            + self.c.w_slack_lin * self.S[0, N]
            + self.c.w_slack_quad * self.S[0, N]**2
        )
        self.opti.minimize(cost)

        # Hard actuator & cart-width-adjusted track constraints
        self.opti.subject_to(self.opti.bounded(-self.c.F_max, self.U, self.c.F_max))
        self.opti.subject_to(self.S >= 0)
        self.opti.subject_to(self.X[0, :] <= self.p.x_limit + self.S)
        self.opti.subject_to(self.X[0, :] >= -self.p.x_limit - self.S)

        s_opts = {
            'print_level': 0,
            'sb': 'yes',
            'max_iter': 300,
            'mu_strategy': 'adaptive',
            'tol': 1e-4,
            'acceptable_tol': 1e-2,
            'acceptable_iter': 5,
        }
        self.opti.solver('ipopt', {'print_time': False}, s_opts)

    def initialize_guess(self, initial_state: np.ndarray) -> None:
        N = self.c.N
        X_guess = np.zeros((4, N + 1))
        U_guess = np.zeros((1, N))
        U_guess[0, :15] = 2.0
        X_guess[:, 0] = initial_state

        for k in range(N):
            X_next = self.f_rk4(X_guess[:, k], float(U_guess[0, k]), self.c.dt)
            X_guess[:, k + 1] = np.array(X_next).flatten()

        self.opti.set_initial(self.X, X_guess)
        self.opti.set_initial(self.U, U_guess)
        self.opti.set_initial(self.S, 0.0)

    def compute_control(self, state: np.ndarray):
        self.opti.set_value(self.X0, state)

        t_start = time.perf_counter()
        try:
            sol = self.opti.solve()
            X_sol = np.array(sol.value(self.X))
            U_sol = np.array(sol.value(self.U)).flatten()
            S_sol = np.array(sol.value(self.S)).flatten()
        except RuntimeError as e:
            print(f"Solver fallback triggered: {e}")
            X_sol = np.array(self.opti.debug.value(self.X))
            U_sol = np.array(self.opti.debug.value(self.U)).flatten()
            S_sol = np.array(self.opti.debug.value(self.S)).flatten()
        solve_ms = (time.perf_counter() - t_start) * 1000.0

        # Warm-start next frame by shifting the solution left by 1 step
        self.opti.set_initial(self.X, np.hstack([X_sol[:, 1:], X_sol[:, -1:]]))
        self.opti.set_initial(self.U, np.append(U_sol[1:], U_sol[-1]).reshape(1, -1))
        self.opti.set_initial(self.S, np.append(S_sol[1:], S_sol[-1]).reshape(1, -1))

        return float(U_sol[0]), X_sol, solve_ms, float(np.max(S_sol))