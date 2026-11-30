"""Street flooding: standing water per lane and manhole geysers.

In a cloudburst the storm drains back up: water stands on low streets, deeper at the kerb than
at the crown of the road, and manhole covers lift as the sewer below fills, throwing a fountain
of water out of the lane. Human drivers slow down, pick the shallowest lane and steer around the
fountains; an automated car that simply stops in the shallow lane leaves everyone else the deep
water (San Francisco, Oak Street, November 2026).

``FloodMap`` holds what is on the road right now and answers the questions the traffic model,
the ego car and the renderer ask:

* ``depth(lane, s)``: water depth (m) at a point of a driving lane;
* ``limit(lane, s)``: the speed a driver should be doing there (slow down before the water);
* ``geysers``: fountain positions, the lane they sit in and their pulsing jet height.

The incident manager (``events.py``) creates and removes floods; the traffic simulation keeps
cars out of deep lanes and fountains with lane closures, and slows them in the water.

How a manhole fountain is modelled. A surcharged storm sewer holds water at a pressure head
``H`` above the street; through the lifted cover it leaves at ``v0 = sqrt(2 g H)`` (Torricelli)
and rises to about ``H``. In a city cloudburst ``H`` is small: the Oak Street fountains boil
0.3-1 m out of the water as a wide churning mound of foam, not a tall jet. The head is not
steady: it breathes with the inflow and jumps when air trapped in the pipe escapes, so
``Geyser.jet(t)`` is a slow two-tone oscillation plus seeded surges. Everything is a pure
function of time, so a replay draws the same water:

* ``spray(t)``: ballistic water thrown out of the boil. Each of ``n`` slots relaunches every
  flight time with a hashed elevation (62-88 degrees) and azimuth at the exit speed of its launch
  moment, follows ``z = vz t - g t^2 / 2``, grows as it breaks up and fades out; nothing is stored.
* ``churn(t)``: foam lumps at the surface, born at the boil and carried outward (every other one
  downstream), bobbing as they go and breaking up.
* ``thrust(t)``: the momentum flux ``rho A v0^2 = 2 rho g A H`` of the jet core: what a car parked
  over the manhole is lifted with (about 3 kN for a 0.75 m boil, a fifth of the car's weight).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WADE_SPEED = 15 / 3.6  # m/s: how fast to drive through standing water
DEEP = 0.25  # m: deeper water is not driven through (drivers change lanes)
STALL = 0.35  # m: the engine ingests water and dies (air intake height of a sedan)
GEYSER_RADIUS = 1.5  # m around a lifted manhole that a car must not enter
GEYSER_BLOCK = 7.0  # m of lane closed to traffic before and after a fountain
SLOWDOWN = 2.0  # m/s^2: drivers brake this hard for water ahead
G = 9.81
RHO = 1000.0  # kg/m^3
JET_RADIUS = 0.25  # m: the dense core of the jet out of a 0.6 m manhole


def _hash(*xs) -> np.ndarray:
    """Deterministic pseudo-random numbers in [0, 1) from numbers (the shader trick)."""
    a = np.zeros(np.broadcast(*[np.asarray(x, float) for x in xs]).shape)
    for x, k in zip(xs, (12.9898, 78.233, 37.719, 4.581)):
        a = a + np.asarray(x, float) * k
    return np.mod(np.sin(a) * 43758.5453, 1.0)


@dataclass(eq=False)
class Geyser:
    """A manhole fountain in the middle of a lane."""

    x: float
    y: float
    lane: int
    s: float
    height: float  # nominal jet height (m) = the sewer's pressure head above the street
    phase: float = 0.0
    period: float = 3.0  # the head breathes every few seconds

    def jet(self, t: float) -> float:
        """Jet height at time ``t``: a breathing head plus a surge every few cycles (air escaping)."""
        w = 2 * math.pi / self.period
        k = 0.62 + 0.22 * math.sin(w * t + self.phase) + 0.1 * math.sin(2.7 * w * t + 2 * self.phase)
        cycle = 3.0 * self.period
        n = math.floor((t + self.phase) / cycle)
        if float(_hash(n, self.phase)) > 0.55:
            dt = (t + self.phase) - (n + 0.5) * cycle
            k += 0.45 * math.exp(-dt * dt / 0.35)
        return self.height * k

    def exit_speed(self, t: float) -> float:
        return math.sqrt(2 * G * self.jet(t))

    def thrust(self, t: float) -> float:
        """Upward force (N) of the jet core on whatever covers the manhole: rho A v0^2."""
        return RHO * math.pi * JET_RADIUS**2 * 2 * G * self.jet(t)

    def spray(self, t: float, n: int = 32) -> np.ndarray:
        """Water blobs thrown out of the manhole: ``(n, 5)`` rows of x, y, z (m, from the manhole,
        z up), radius and opacity. Blobs that have fallen back into the water have opacity 0."""
        life = 2 * math.sqrt(2 * G * 1.2 * self.height) / G  # flight time of a steep blob at a strong surge
        j = np.arange(n)
        tj = t + j * life / n + self.phase * 7.0
        cycle = np.floor(tj / life)
        tau = tj - cycle * life  # age of the blob in slot j
        u1, u2, u3 = _hash(j, cycle, self.phase), _hash(j + 0.5, cycle, self.phase), _hash(j, cycle + 0.5, self.phase)
        v0 = np.sqrt(2 * G * np.array([self.jet(t - a) for a in tau]))  # exit speed when it left
        elev = np.radians(62.0 + 26.0 * u1)
        vz, vh = v0 * np.sin(elev), v0 * np.cos(elev)
        az = 2 * math.pi * u2
        z = vz * tau - 0.5 * G * tau**2
        frac = tau / life
        radius = (0.035 + 0.03 * self.height) * (1.0 + 1.0 * frac) * (0.7 + 0.6 * u3)
        alpha = np.where(z > 0.0, 0.9 * np.sqrt(np.clip(1.0 - frac, 0.0, 1.0)), 0.0)
        return np.column_stack([vh * np.cos(az) * tau, vh * np.sin(az) * tau, np.maximum(z, 0.0), radius, alpha])

    @property
    def foam_radius(self) -> float:
        """Radius (m) of the white water around the boil."""
        return 0.6 + 0.9 * self.height

    def churn(self, t: float, n: int = 14, life: float = 2.6) -> np.ndarray:
        """Foam lumps churned up at the surface: ``(n, 6)`` rows of x, y (m, from the manhole, +x =
        downstream), size (m, long half-axis), heading (rad), bob (m above the surface) and opacity.
        Each slot is born at the boil, drifts outward (every other one downstream, as the outflow
        carries it) and breaks up over ``life`` seconds."""
        j = np.arange(n)
        tj = t + j * life / n + self.phase * 3.0
        cycle = np.floor(tj / life)
        frac = (tj - cycle * life) / life
        u1, u2, u3 = _hash(j, cycle, self.phase + 1.0), _hash(j + 0.25, cycle, self.phase), _hash(j, cycle + 0.25, self.phase)
        R = self.foam_radius
        az = 2 * math.pi * u1
        r = R * (0.3 + 1.1 * frac) * (0.8 + 0.4 * u2)
        odd = j % 2 == 1
        x = r * np.cos(az) + np.where(odd, 1.6 * R * frac, 0.0)
        y = r * np.sin(az) * np.where(odd, 0.6, 1.0)
        size = (0.12 + 0.1 * self.height) * (0.7 + 0.6 * u3) * (1.0 - 0.4 * frac)
        bob = 0.04 * self.height * np.sin(2 * math.pi * (2.0 * frac + u2)) * (1.0 - frac)
        alpha = 0.95 * np.sqrt(1.0 - frac)
        return np.column_stack([x, y, size, az + 1.2 * frac, bob, alpha])


@dataclass(eq=False)
class Puddle:
    """Standing water over a span of one driving lane."""

    lane: int
    s0: float
    s1: float
    depth: float  # m


@dataclass
class FloodMap:
    puddles: dict[int, list[Puddle]] = field(default_factory=dict)  # lane -> puddles
    geysers: list[Geyser] = field(default_factory=list)
    version: int = 0  # bumped on every change (the renderer redraws the water)

    def clear(self) -> None:
        self.puddles.clear()
        self.geysers.clear()
        self.version += 1

    def add(self, puddles: list[Puddle], geysers: list[Geyser]) -> None:
        for p in puddles:
            self.puddles.setdefault(p.lane, []).append(p)
        self.geysers.extend(geysers)
        self.version += 1

    def remove(self, puddles: list[Puddle], geysers: list[Geyser]) -> None:
        for p in puddles:
            lst = self.puddles.get(p.lane, [])
            if p in lst:
                lst.remove(p)
            if not lst:
                self.puddles.pop(p.lane, None)
        for g in geysers:
            if g in self.geysers:
                self.geysers.remove(g)
        self.version += 1

    def __bool__(self) -> bool:
        return bool(self.puddles or self.geysers)

    # ------------------------------------------------------------------ queries
    def depth(self, lane_id: int, s: float) -> float:
        """Water depth (m) at ``s`` on a driving lane (0 when dry)."""
        return max((p.depth for p in self.puddles.get(lane_id, ()) if p.s0 <= s <= p.s1), default=0.0)

    def depth_ahead(self, lane_id: int, s: float, dist: float) -> float:
        """Deepest water on a lane between ``s`` and ``s + dist``."""
        return max((p.depth for p in self.puddles.get(lane_id, ()) if p.s1 >= s and p.s0 <= s + dist), default=0.0)

    def limit(self, lane_id: int, s: float, decel: float = SLOWDOWN, length: float = 0.0) -> float:
        """Speed limit (m/s) from standing water for a car whose front is at ``s``: wading speed
        until its rear (``length`` behind) is out, braking smoothly before the water."""
        best = math.inf
        for p in self.puddles.get(lane_id, ()):
            if p.s1 < s - length:
                continue
            gap = max(p.s0 - s, 0.0)
            best = min(best, math.sqrt(WADE_SPEED**2 + 2 * decel * gap))
        return best

    def geysers_on(self, lane_id: int) -> list[Geyser]:
        return [g for g in self.geysers if g.lane == lane_id]

    def nearest_geyser(self, x: float, y: float) -> tuple[float, Geyser | None]:
        best, best_g = math.inf, None
        for g in self.geysers:
            d = math.hypot(g.x - x, g.y - y)
            if d < best:
                best, best_g = d, g
        return best, best_g


def box_distance(px: float, py: float, x: float, y: float, yaw: float, length: float, width: float) -> float:
    """Distance from a point to a car's footprint (an oriented box centred at x, y); 0 inside."""
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = px - x, py - y
    lx, ly = abs(dx * c + dy * s) - length / 2, abs(-dx * s + dy * c) - width / 2
    return math.hypot(max(lx, 0.0), max(ly, 0.0)) + min(max(lx, ly), 0.0)
