"""Privileged expert driver: the teacher that produces demonstrations for pre-training.

It sees the simulator state (lane geometry, the planned route, the junction manager's
permission and the IDM advice that already accounts for lights, stop signs, pedestrians,
closures and the car ahead) and outputs the same direct controls the learned policy must
produce: steer, throttle, brake and gear. Like the CARLA autopilot used by LBC / Roach /
TransFuser, it is a rule-based driver; the camera policy learns to imitate it, then RL
improves on it.

Lane choice weighs, for every lane of the street, closures ahead (road works, manhole fountains,
deep water), the deepest water ahead and whether the lane allows the planned turn, and changes
one lane at a time toward the best. While changing lanes it takes its speed from the lane it is
moving into, so a closed lane ahead makes it go around instead of stopping in front of it, and
it keeps rolling at wading speed through floods rather than freezing in them. When the lane it
needs has no gap it drops back behind the cars there rather than keeping pace beside them until
the turn is missed.
"""

from __future__ import annotations

import math

import numpy as np

from ..backends.mujoco.vehicle import GEARS, STEER_MAX, WHEEL_BASE, EgoState, auto_gear
from ..geometry import Polyline, offset_points
from ..traffic.flood import GEYSER_RADIUS, box_distance
from ..traffic.sim import LANE
from .ego import EgoTracker

LOOK = 75.0  # m: closures and water this far ahead decide the lane
CHANGE_LOOK = 12.0  # m: shortest pure-pursuit look-ahead while changing lanes (see ``act``)


class ExpertDriver:
    def __init__(self, tracker: EgoTracker, noise: float = 0.0, rng: np.random.Generator | None = None) -> None:
        self.tr = tracker
        self.noise = noise  # DART-style action noise for data collection (labels stay clean)
        self.rng = rng or np.random.default_rng(0)
        self.reset()

    def reset(self) -> None:
        self.integral = 0.0
        self.gear = "1"
        self.lc_lane: int | None = None
        self.lc_blocked: tuple[int, float] | None = None  # (lane, s) it needs but has no gap in

    # ---------------------------------------------------------------- lateral
    def _lane_cost(self, v, lane, li: int) -> float:
        """How bad lane ``li`` of the current street is: closures, water, the planned turn, distance."""
        sim, net = self.tr.sim, self.tr.net
        tgt = net.lanes[li]
        s = v.s * tgt.length / max(lane.length, 1e-3)
        cost = 0.05 * abs(tgt.index - lane.index)
        # closures count over the whole stretch of water ahead, not just LOOK: a fountain can sit
        # 50 m into a flood, and changing into its lane only to change back is how a car ends up
        # stopped in the water waiting for a gap
        look = LOOK
        for p in sim.flood.puddles.get(li, ()):
            if p.s1 >= s and p.s0 <= s + LOOK:
                look = max(look, p.s1 - s + 10.0)
        if sim.static_block_ahead(li, s) < look:
            cost += 100.0
        cost += 10.0 * sim.flood.depth_ahead(li, s, LOOK)
        if v.next_de is not None and v.next_de not in tgt.out_conns:
            cost += 1.0
        return cost

    def _target_path(self) -> np.ndarray:
        tr, v, net = self.tr, self.tr.veh, self.tr.net
        self.lc_blocked = None
        if v.on == LANE:
            lane = net.lanes[v.elem]
            de = net.dedges[lane.dedge]
            if len(de.drive) > 1 and not v.granted:  # move toward the best lane, one lane at a time
                costs = {li: self._lane_cost(v, lane, li) for li in de.drive}
                best = min(costs, key=costs.get)
                if costs[best] < costs[lane.id] - 0.02:
                    k = lane.index
                    nxt = de.drive[k + (1 if net.lanes[best].index > k else -1)]
                    s_new = v.s * net.lanes[nxt].length / max(lane.length, 1e-3)
                    if self.lc_lane == nxt or tr.sim._gap_for_change(nxt, s_new, v):
                        self.lc_lane = nxt
                        target = net.lanes[nxt]
                        return target.path.sub(max(s_new - 5, 0), min(s_new + 60, target.length))
                    if costs[best] < costs[lane.id] - 0.5:  # needed for the turn or to get round a closure
                        self.lc_blocked = (nxt, s_new)
            self.lc_lane = None
        return tr.path_ahead(80.0)

    def _steer(self, st: EgoState, path: np.ndarray, min_look: float = 5.0) -> float:
        pl = Polyline(path)
        rx = st.x - math.cos(st.yaw) * WHEEL_BASE / 2
        ry = st.y - math.sin(st.yaw) * WHEEL_BASE / 2
        s0, _ = pl.project((rx, ry))
        ld = float(np.clip(4.0 + 0.55 * abs(st.speed), min_look, 22.0))
        tx, ty = pl.point_at(s0 + ld)
        if s0 + ld > pl.length:  # extend straight past the end of the known path
            h = pl.end_heading
            extra = s0 + ld - pl.length
            tx, ty = tx + math.cos(h) * extra, ty + math.sin(h) * extra
        alpha = math.atan2(ty - ry, tx - rx) - st.yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        delta = math.atan2(2 * WHEEL_BASE * math.sin(alpha), ld)
        return float(np.clip(delta / STEER_MAX, -1.0, 1.0))

    # ---------------------------------------------------------------- longitudinal
    def _pedals(self, st: EgoState, dt: float) -> tuple[float, float]:
        v, sim, net = self.tr.veh, self.tr.sim, self.tr.net
        lane = net.lanes[v.elem] if v.on == LANE else None
        limit = lane.speed_limit if lane is not None else net.connectors[v.elem].speed_limit
        a_adv = float(np.clip(v.a, -8.0, 2.5))
        if lane is not None:
            limit = min(limit, sim.flood.limit(lane.id, v.s, length=v.length))
            if self.lc_lane is not None:  # changing lanes: go by the lane we move into (and the car ahead)
                s_new = v.s * net.lanes[self.lc_lane].length / max(lane.length, 1e-3)
                a_new = sim.lane_advice(v, self.lc_lane, s_new)
                a_cur = sim.lane_advice(v, lane.id, v.s, blocks=False)
                a_adv = float(np.clip(min(a_new, a_cur), -8.0, 2.5))
                limit = min(limit, sim.flood.limit(self.lc_lane, s_new, length=v.length))
        cmd, dist = self.tr.command()
        v_ref = float(np.clip(st.speed + a_adv * 0.6, 0.0, limit))
        if self.lc_blocked is not None:
            # the lane it needs has no gap: drop back behind the car(s) there instead of keeping
            # pace beside them until the turn is missed (never below a crawl: no blocking stop)
            li, s_new = self.lc_blocked
            beside = [o.v for o in sim.lane_veh[li] if abs(o.s - s_new) < 15.0]
            if beside:
                v_ref = min(v_ref, max(min(beside) - 2.0, 2.0))
        if self._fountain_ahead(st):
            v_ref = 0.0
        if cmd in ("left", "right", "uturn") and dist < 25:
            v_ref = min(v_ref, 6.0)
        err = v_ref - st.speed
        grade = 9.81 * math.sin(-st.pitch)  # uphill needs more throttle
        if v_ref < 0.2 and st.speed < 0.6:
            self.integral = 0.0
            return 0.0, 0.45  # hold at standstill
        if err < -0.4 or a_adv < -1.5:
            self.integral = 0.0
            return 0.0, float(np.clip(-a_adv / 7.0 + max(-err, 0.0) * 0.15, 0.05, 1.0))
        self.integral = float(np.clip(self.integral + err * dt, -3.0, 3.0))
        throttle = 0.12 * err + 0.05 * self.integral + 0.03 * grade + 0.04 * v_ref / 10.0
        return float(np.clip(throttle, 0.0, 1.0)), 0.0

    def _fountain_ahead(self, st: EgoState) -> bool:
        """Would the car touch a manhole fountain within the next second or so on its heading?"""
        flood = self.tr.sim.flood
        if not flood.geysers or st.speed < 0.3:
            return False
        d, _ = flood.nearest_geyser(st.x, st.y)
        if d > 25.0:
            return False
        c, s = math.cos(st.yaw), math.sin(st.yaw)
        reach = min(max(st.speed * 1.2, 2.0), 12.0)
        for g in flood.geysers:
            for ahead in (reach / 2, reach):
                if box_distance(g.x, g.y, st.x + c * ahead, st.y + s * ahead, st.yaw, self.tr.length, 1.85) < GEYSER_RADIUS + 0.2:
                    return True
        return False

    # ---------------------------------------------------------------- action
    def act(self, st: EgoState, dt: float = 0.1) -> tuple[float, float, float, int]:
        path = self._target_path()
        # a lane change spreads over 15-20 m whatever the speed: at the short look-ahead of a
        # slow car it would start from a standstill at nearly full lock and counter-steer at
        # once, which the autopilot survives but an agent imitating it overshoots (it copies
        # the lock, misses the counter-steer and turns off the road)
        steer = self._steer(st, path, CHANGE_LOOK if self.lc_lane is not None else 5.0)
        throttle, brake = self._pedals(st, dt)
        self.gear = auto_gear(self.gear if not st.shifting else self.gear, st.speed, throttle)
        return steer, throttle, brake, GEARS.index(self.gear)

    def noisy(self, action: tuple[float, float, float, int]) -> tuple[float, float, float, int]:
        """Perturbed action actually executed while recording (DART); the label stays ``action``."""
        if self.noise <= 0:
            return action
        steer, throttle, brake, gear = action
        steer = float(np.clip(steer + self.rng.normal(0, 0.25 * self.noise), -1, 1))
        if brake == 0.0:
            throttle = float(np.clip(throttle + self.rng.normal(0, 0.2 * self.noise), 0, 1))
        return steer, throttle, brake, gear


__all__ = ["ExpertDriver", "offset_points"]
