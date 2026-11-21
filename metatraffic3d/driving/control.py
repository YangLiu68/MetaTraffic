"""Cruise control and automatic gearbox: a target speed -> throttle, brake and gear.

The autopilot decides how fast it wants to go (``ExpertDriver.v_ref``) and turns that into
pedals with this controller. An agent can do the same: it predicts the target speed from its
cameras and hands it to the same controller, which only reads the car's own speedometer and
inclinometer. Cloning the pedals directly instead goes wrong in closed loop: the throttle that
pulls a car away depends on the slope and the load, and a policy that pressed too little on
one frame sees the same frame again, presses too little again and never moves. The
controller's integral keeps adding throttle until the car moves at the speed asked for.
"""

from __future__ import annotations

import math

import numpy as np

from ..backends.mujoco.vehicle import GEARS, auto_gear

LOOK = 0.6  # s: the target speed is the speed the driver wants this far ahead (v + a * LOOK)


class SpeedControl:
    """PI speed controller with hill feed-forward; ``reset()`` at the start of every episode."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0

    def __call__(self, v_ref: float, speed: float, pitch: float, dt: float, accel: float | None = None):
        """(throttle, brake) for target speed ``v_ref`` (m/s). ``accel`` is the acceleration the
        driver wants (the autopilot knows it from its car-following model); without it, the one
        the target implies, (v_ref - speed) / LOOK."""
        err = v_ref - speed
        if v_ref < 0.2 and speed < 0.6:
            self.integral = 0.0
            return 0.0, 0.45  # hold at standstill
        a = err / LOOK if accel is None else accel
        if err < -0.4 or a < -1.5:
            self.integral = 0.0
            return 0.0, float(np.clip(-a / 7.0 + max(-err, 0.0) * 0.15, 0.05, 1.0))
        self.integral = float(np.clip(self.integral + err * dt, -3.0, 3.0))
        grade = 9.81 * math.sin(-pitch)  # uphill needs more throttle
        throttle = 0.12 * err + 0.05 * self.integral + 0.03 * grade + 0.04 * v_ref / 10.0
        return float(np.clip(throttle, 0.0, 1.0)), 0.0


class SpeedDriver:
    """An agent's target speed -> pedals and gear, from its observation's state vector alone
    (speed, gear and slope: ``DrivingEnv._observe``)."""

    def __init__(self, dt: float = 0.1) -> None:
        self.dt = dt
        self.ctl = SpeedControl()
        self.reset()

    def reset(self) -> None:
        self.ctl.reset()
        self.gear = "1"

    def __call__(self, v_ref: float, state: np.ndarray) -> tuple[float, float, int]:
        speed = float(state[0]) * 15.0
        pitch = math.asin(float(np.clip(state[10], -1.0, 1.0)))
        throttle, brake = self.ctl(max(v_ref, 0.0), speed, pitch, self.dt)
        self.gear = auto_gear(self.gear, speed, throttle)
        return throttle, brake, GEARS.index(self.gear)
