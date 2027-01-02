import numpy as np
import casadi as ca
from src.config import PhysicsParams, EKFParams


class ExtendedKalmanFilter:
    #Discrete-time Extended Kalman Filter (EKF) for the nonlinear cart-pole
    def __init__(self, physics: PhysicsParams, ekf_cfg: EKFParams, dt: float):
        self.p = physics
        self.dt = dt

        # Measurement matrix H: sensors observe ONLY x (index 0) and theta (index 2)
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ])

        # Process noise covariance (model uncertainty) & Measurement noise covariance (sensor variance)
        self.Q = np.diag([ekf_cfg.q_x, ekf_cfg.q_xdot, ekf_cfg.q_theta, ekf_cfg.q_thetadot])
        self.R = np.diag([ekf_cfg.sigma_x**2, ekf_cfg.sigma_theta**2])

        # State estimate x_hat and 4x4 error covariance matrix P
        self.x_hat = np.zeros(4)
        self.P = np.eye(4) * 0.1

        # Build CasADi RK4 state transition + its exact 4x4 Jacobian df_rk4/dx
        self.f_rk4, self.J_x = self._build_model_and_jacobian()

    def _build_model_and_jacobian(self):
        #Build symbolic RK4 dynamics and compute its exact Jacobian via AutoDiff.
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
        f_cont = ca.Function('ekf_f_cont', [X_s, U_s], [X_dot])

        k1 = f_cont(X_s, U_s)
        k2 = f_cont(X_s + 0.5 * dt_s * k1, U_s)
        k3 = f_cont(X_s + 0.5 * dt_s * k2, U_s)
        k4 = f_cont(X_s + dt_s * k3, U_s)
        X_next = X_s + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        f_rk4 = ca.Function('ekf_f_rk4', [X_s, U_s, dt_s], [X_next])

        # Exact 4x4 Jacobian matrix F_k = d(X_next) / d(X_s)
        J_sym = ca.jacobian(X_next, X_s)
        J_x = ca.Function('ekf_J_x', [X_s, U_s, dt_s], [J_sym])

        return f_rk4, J_x

    def reset(self, initial_estimate: np.ndarray) -> None:
        #Initialize the filter state estimate and starting uncertainty
        self.x_hat = np.array(initial_estimate, dtype=float).copy()
        self.P = np.diag([0.01, 0.1, 0.01, 0.1])

    def predict(self, force: float) -> np.ndarray:
        # Linearize dynamics around the current estimate to get 4x4 Jacobian F_k
        F_k = np.array(self.J_x(self.x_hat, force, self.dt))

        # Predict next state using full nonlinear RK4
        self.x_hat = np.array(self.f_rk4(self.x_hat, force, self.dt)).flatten()

        # Predict next uncertainty covariance: P = F * P * F^T + Q
        self.P = F_k @ self.P @ F_k.T + self.Q
        return self.x_hat.copy()

    def update(self, measurement: np.ndarray) -> np.ndarray:
        # Innovation (residual): difference between actual sensor reading and prediction
        y = measurement - (self.H @ self.x_hat)

        # Innovation covariance: S = H * P * H^T + R
        S = self.H @ self.P @ self.H.T + self.R

        # Optimal Kalman Gain: K = P * H^T * S^-1
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Correct the state estimate
        self.x_hat = self.x_hat + K @ y

        # Joseph-form covariance update (guarantees P stays symmetric & positive-definite)
        I_KH = np.eye(4) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x_hat.copy()