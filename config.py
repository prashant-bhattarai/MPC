from dataclasses import dataclass


@dataclass
class PhysicsParams:
    M: float = 1.0               # Cart mass (kg)
    m: float = 0.1               # Pendulum mass (kg)
    l: float = 0.5               # Distance to pendulum center of mass (m)
    g: float = 9.81              # Gravity (m/s^2)
    x_max: float = 1.5           # Physical track wall position (+/- m)
    cart_half_width: float = 0.15  # Half-width of cart body (m)

    @property
    def x_limit(self) -> float:
        return self.x_max - self.cart_half_width        #Max allowed cart center position so the cart body stays inside walls.


@dataclass
class MPCParams:
    N: int = 60                  # Prediction horizon steps (60 * 0.03s = 1.8s)
    dt: float = 0.03             # Control & integration timestep (s)
    F_max: float = 15.0          # Max motor force (+/- N)

    # Stage cost weights: [x, x_dot, 1 - cos(theta), theta_dot, u]
    w_x: float = 1.0
    w_xdot: float = 0.5
    w_theta: float = 100.0
    w_thetadot: float = 1.0
    w_u: float = 0.05

    # Terminal cost weights (strict at end of horizon)
    wn_x: float = 20.0
    wn_xdot: float = 10.0
    wn_theta: float = 500.0
    wn_thetadot: float = 50.0