"""PD controllers for CartPole stabilization (v0.1 MVP)."""

from __future__ import annotations

import numpy as np


class PDController:
    """Proportional-derivative controller keeping cart centered and pole upright."""

    def __init__(
        self,
        kp: float = 50.0,
        kd: float = 5.0,
        kp_theta: float = 100.0,
        kd_theta: float = 10.0,
    ) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.kp_theta = float(kp_theta)
        self.kd_theta = float(kd_theta)

    def act(self, obs: np.ndarray) -> float:
        x, x_dot, theta, theta_dot = obs
        force = (
            -self.kp * x
            - self.kd * x_dot
            - self.kp_theta * theta
            - self.kd_theta * theta_dot
        )
        return float(np.clip(force, -20.0, 20.0))


PD_STIFF = PDController(kp=50, kd=5, kp_theta=100, kd_theta=10)
PD_COMPLIANT = PDController(kp=20, kd=3, kp_theta=60, kd_theta=6)


def make_pd(stiff: bool = True) -> PDController:
    """Return a fresh PDController instance for the requested preset."""
    if stiff:
        return PDController(kp=50, kd=5, kp_theta=100, kd_theta=10)
    return PDController(kp=20, kd=3, kp_theta=60, kd_theta=6)
