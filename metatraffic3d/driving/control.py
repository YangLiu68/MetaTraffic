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
HOLD = 0.2  # m/s: a target below this, with the car below HOLD_SPEED, holds the brake at standstill
HOLD_SPEED = 0.6
# Waiting at a stop line the autopilot asks for about 0.16 m/s (its car-following model would close
# the last half metre to the line) and is held by the 0.2 m/s band. A policy regressing that target
# lands anywhere within its error (~0.4 m/s) of it, and above 0.2 m/s the brake lets go and it
# creeps over the line. So whether to stop is a separate yes/no output (DriveFormer ``hold_head``,
# trained below STOP_DOMAIN m/s on ``v_ref < HOLD``); moving off, the autopilot asks for 0.8 m/s
# or more (median), and a policy that decided to go asks for at least POLICY_GO.
STOP_DOMAIN = 2.0  # m/s
POLICY_GO = 0.5  # m/s
POLICY_HOLD = 0.5  # m/s: a wider hold band, for policies without the yes/no output (evaluate --hold)
STOP_SIGN_WAIT = 2.0  # s standing at a stop sign before a policy with the stop output moves off anyway
UNFREEZE_WAIT = 5.0  # s standing still mid-block, no light or sign ahead, before a policy with the stop output creeps on
UNFREEZE_DIST = 20.0  # m: mid-block = this far from the next junction (nearer, waits for cross traffic are real)
UNFREEZE_GO = 1.0  # m/s: the crawl it moves off at (the autopilot creeps round a fountain at 0.7-1)
UNFREEZE_S = 8.0  # s
# s standing within UNFREEZE_DIST m of a junction with the light reader sure of a green light or none (``evaluate
# --junction-wait``): once nothing says stop, the autopilot stood longer than this 2 times in 206 (150 episodes)
JUNCTION_WAIT = 20.0
STANDSTILL = 0.1  # m/s
# m/s (``evaluate --creep``): mid-block, time below this counts towards UNFREEZE_WAIT, not only time below STANDSTILL.
# Near a fountain the autopilot's target flips between 0 and 0.8 m/s (its fountain check is off below 0.3 m/s) and it
# inches on at 0.2-0.3 m/s (3 of its 150 episodes, 13-41 s); the stop output copied the flicker without the progress
# and d23 inched 2 m in 27 s that way (flood city 2 route 1), too fast to count as standing still.
CREEP = 0.5
RELEASE_S = 5.0  # s
STOP_LINE = 4.0  # m: at a stop sign, a stop counts below STOP_LINE_SPEED within this of the line (traffic.sim)
STOP_LINE_SPEED = 0.3  # m/s
ARRIVE = 4.0  # m: within this of the destination below 1 m/s the ego has arrived (EgoTracker)


def held(v_ref, speed):
    """The target the autopilot effectively drives with: 0 where cruise control holds the brake
    (``v_ref`` and ``speed`` are tensors or arrays of the same shape)."""
    return v_ref * ~((v_ref < HOLD) & (speed < HOLD_SPEED))


class StopSign:
    """The rule of the road on top of the yes/no stop output: at a stop sign, stop, then go.

    The stop output sees the last 0.8 s, and a car standing at a stop sign looks the same before
    and after it has stopped there. The autopilot hardly ever stands still at a sign (it only has
    to get below 0.3 m/s within 4 m of the line, then goes unless something crosses), so standing at
    one was learned from its waits for cross traffic, and d17 stood at a sign with nothing coming
    until the episode ended. After ``wait`` s at a standstill with the light reader sure the junction
    has a stop sign, the policy moves off, and it is not stopped again for RELEASE_S s or until it is
    above STOP_DOMAIN. Call every step; ``reset()`` per episode; ``wait`` 0 turns it off."""

    def __init__(self, dt: float = 0.1, wait: float = STOP_SIGN_WAIT) -> None:
        self.dt, self.wait = dt, wait
        self.reset()

    def reset(self) -> None:
        self.still = 0.0  # s at a standstill
        self.release = 0.0  # s left during which the stop output is overruled

    def __call__(self, stop: bool, speed: float, p_sign: float) -> bool:
        """Whether to stop, given the stop output's verdict, the speed and the probability of a sign."""
        self.still = self.still + self.dt if speed < STANDSTILL else 0.0
        self.release = 0.0 if speed >= STOP_DOMAIN else max(self.release - self.dt, 0.0)
        if self.wait > 0.0 and stop and p_sign > 0.5 and self.still >= self.wait - 1e-6:
            self.release = RELEASE_S
        return stop and self.release < 1e-6


class Unfreeze:
    """Do not freeze: standing still mid-block with nothing to wait for, creep on.

    In 150 autopilot episodes (speed_expert12/13, route_expert16, flood_expert19/21/22) the autopilot
    never stood over UNFREEZE_WAIT s more than UNFREEZE_DIST m from a junction with no light or sign
    ahead, except twice in flooded dead ends; there it creeps round a fountain (its fountain check is
    off below 0.3 m/s). The stop output learned to stop near fountains but not to creep off again, and
    d22 / d23 stood still for the rest of the route (flood city 6 route 2, city 2 routes 2 and 4), as
    the robotaxi in the Oak St flood did. After ``wait`` s at a standstill with the light reader sure
    of no red, amber or stop sign and the junction (``dist``, m) over UNFREEZE_DIST m away, the stop
    output is overruled for UNFREEZE_S s or until the car is above STOP_DOMAIN, and the car crawls at
    UNFREEZE_GO or more meanwhile (``release`` > 0; the lane decision steers). Call every step;
    ``reset()`` per episode; ``wait`` 0 = off.

    ``near_wait`` (s, 0 = off): the same nearer the junction, after that long at a standstill with the
    reader sure of a green light or none all the while (JUNCTION_WAIT). d23 stood 2.4 m before the
    line of a left turn on a green for 40 s until the episode ended (standard city 6 route 4), the
    autopilot in its place creeping on; once the light is green or there is none, the autopilot
    stands over JUNCTION_WAIT s within UNFREEZE_DIST m of a junction 2 times in 206.

    ``creep`` (m/s): mid-block, time below this speed counts as standing (STANDSTILL; CREEP also counts
    inching on)."""

    def __init__(self, dt: float = 0.1, wait: float = UNFREEZE_WAIT, near_wait: float = 0.0,
                 creep: float = STANDSTILL) -> None:
        self.dt, self.wait, self.near_wait, self.creep = dt, wait, near_wait, creep
        self.reset()

    def reset(self) -> None:
        self.still = 0.0  # s below ``creep`` (at a standstill by default)
        self.still_go = 0.0  # s at a standstill with the reader sure of no red, amber or stop sign all the while
        self.release = 0.0  # s left during which the stop output is overruled

    def __call__(self, stop: bool, speed: float, p_wait: float, dist: float) -> bool:
        """Whether to stop, given the stop output's verdict, the speed, the reader's probability of a red,
        amber or stop sign ahead and the metres to the next junction."""
        self.still = self.still + self.dt if speed < self.creep else 0.0
        self.still_go = self.still_go + self.dt if speed < STANDSTILL and p_wait < 0.5 else 0.0
        self.release = 0.0 if speed >= STOP_DOMAIN else max(self.release - self.dt, 0.0)
        far = self.wait > 0.0 and dist > UNFREEZE_DIST and self.still >= self.wait - 1e-6
        near = self.near_wait > 0.0 and dist <= UNFREEZE_DIST and self.still_go >= self.near_wait - 1e-6
        if stop and p_wait < 0.5 and (far or near):
            self.release = UNFREEZE_S
        return stop and self.release < 1e-6


class FullStop:
    """Two stops the route command makes certain: at a stop sign, stop within STOP_LINE m of the line
    before going on; at the destination, stop. Call every step; True means brake to a stop now.

    The command (``DrivingEnv._observe``) is a one-hot of follow / left / right / straight / U-turn /
    arrive, then the metres to the junction (or the destination) / 100: a navigation system's
    distance, 0 inside a junction. Whether the junction has a stop sign is the light reader's.
    The autopilot slows to a stop at the line and only then gets its turn; the stop output, which
    only sees how fast the car is going, let d18 roll through at 1-2 m/s (city 2 route 3, and the
    traffic model then had to guess which turn it was making). Arriving, it rarely stopped (the
    autopilot's arrivals are 0.6% of the recordings) and drove past the destination."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.done = False  # stopped at this junction's line
        self.prev = math.inf

    def __call__(self, speed: float, command, p_sign: float) -> bool:
        dist = float(command[6]) * 100.0
        if command[5] > 0.5:  # arrive
            return dist < ARRIVE
        if dist > self.prev + 2.0:  # a new street
            self.done = False
        self.prev = dist
        if dist <= 0.05 or p_sign <= 0.5:  # in the junction, or no stop sign
            return False
        if dist < STOP_LINE and speed < STOP_LINE_SPEED:
            self.done = True
        return dist < STOP_LINE and not self.done


class SpeedControl:
    """PI speed controller with hill feed-forward; ``reset()`` at the start of every episode."""

    def __init__(self, hold: float = HOLD) -> None:
        self.hold = hold  # m/s: hold band (``HOLD`` for the autopilot, ``POLICY_HOLD`` for learned targets)
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0

    def __call__(self, v_ref: float, speed: float, pitch: float, dt: float, accel: float | None = None):
        """(throttle, brake) for target speed ``v_ref`` (m/s). ``accel`` is the acceleration the
        driver wants (the autopilot knows it from its car-following model); without it, the one
        the target implies, (v_ref - speed) / LOOK."""
        err = v_ref - speed
        if v_ref < self.hold and speed < HOLD_SPEED:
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

    def __init__(self, dt: float = 0.1, hold: float = HOLD) -> None:
        self.dt = dt
        self.ctl = SpeedControl(hold)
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
