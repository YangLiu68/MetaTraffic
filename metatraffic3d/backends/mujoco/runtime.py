"""Mirror the traffic simulation in MuJoCo: cars, people, lights, props, weather.

``MujocoCity`` owns the compiled model. ``sync`` copies the simulation state into it each
frame (mocap poses on the terrain, parked cars, lamp materials, flashing light bars, cones);
``set_weather`` changes the light, fog and road friction. The ego car is simulated, not synced.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass

import mujoco
import numpy as np

from ...assets import AssetLibrary
from ...traffic.sim import PARKED
from ...traffic.vehicles import TYPES
from ...world import World
from .scene import (
    BOIL_LUMPS,
    CHURN_BLOBS,
    G_PROPS,
    GEYSER_POOL,
    HFIELD_PAD,
    LIT_LAMPS,
    PARKED_POOL,
    PED_POOL,
    PROP_POOLS,
    SPRAY_BLOBS,
    WAKE_POOL,
    WATER_POOL,
    VehicleSlots,
    build_mjcf,
    pool_sizes,
    ypr_quat,
)

HIDDEN = np.array([0.0, 0.0, -60.0])
G_OFF = 4  # geom group that is never drawn (pooled bodies not in use)


def lens_quat(yaw: float) -> np.ndarray:
    """Orientation (w, x, y, z) that turns a lit lens disc (a cylinder along z) to face ``yaw``."""
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    return math.sqrt(0.5) * np.array([c, -s, c, s])


# No headlight spot lights: in MuJoCo's renderer an active spot light leaves the rest of the
# scene unlit (found 2026-11-08, also with castshadow off). Night is a dim, street-lit city:
# low sun and ambient light, glowing traffic lamps, a dark sky.
@dataclass(frozen=True)
class Weather:
    name: str
    sun: tuple[float, float, float]
    ambient: tuple[float, float, float]
    fog: tuple[float, float, float] | None  # fog colour, or None for clear air
    fog_range: tuple[float, float]  # start/end in units of the model extent (100 m)
    friction: float
    headlights: bool


WEATHERS = {
    "clear": Weather("clear", (0.75, 0.73, 0.68), (0.42, 0.42, 0.45), None, (15, 60), 1.0, False),
    "overcast": Weather("overcast", (0.40, 0.41, 0.43), (0.50, 0.50, 0.52), (0.70, 0.72, 0.75), (6, 30), 1.0, False),
    "dusk": Weather("dusk", (0.75, 0.45, 0.25), (0.25, 0.22, 0.25), (0.55, 0.42, 0.40), (6, 30), 1.0, False),
    "night": Weather("night", (0.10, 0.10, 0.15), (0.20, 0.20, 0.26), (0.04, 0.05, 0.08), (2, 12), 0.95, False),
    "rain": Weather("rain", (0.30, 0.31, 0.33), (0.36, 0.37, 0.40), (0.55, 0.57, 0.60), (1.5, 10), 0.65, False),
    "fog": Weather("fog", (0.35, 0.35, 0.36), (0.55, 0.55, 0.56), (0.78, 0.79, 0.80), (0.2, 2.2), 0.85, False),
}


class MujocoCity:
    def __init__(self, world: World, out_dir: str, npc: int, slots: VehicleSlots | None = None,
                 assets: AssetLibrary | None = None) -> None:  # fmt: skip
        self.world = world
        self.assets = assets or AssetLibrary()
        self.slots = slots or VehicleSlots(npc=npc)
        self.slots.npc = npc
        self.xml_path = build_mjcf(world, out_dir, self.assets, self.slots)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        m = self.model
        mid = lambda name: m.body_mocapid[m.body(name).id]  # noqa: E731
        self.parked_pool: dict[str, list[tuple[int, int]]] = {}  # type -> [(mocap id, paint geom)]
        if self.slots.parked:
            for t, n in PARKED_POOL.items():
                self.parked_pool[t] = [(mid(f"parked_{t}_{i}"), m.geom(f"parked_{t}_{i}_paint").id
                                        if self._has_geom(f"parked_{t}_{i}_paint") else -1) for i in range(n)]  # fmt: skip
        self.spot_xy = np.array([s.pose[:2] for s in world.net.spots]) if world.net.spots else np.zeros((0, 2))
        self.parked_radius = 110.0
        self.focus = None  # (x, y) the parked-car pool is filled around; None = map centre
        self.pools: dict[str, list[int]] = {}
        self.paint: dict[int, int] = {}  # mocap id -> paint geom
        self.bars: dict[int, tuple[int, int]] = {}
        if npc:
            for t, n in pool_sizes(npc).items():
                ids = []
                for i in range(n):
                    name = f"npc_{t}_{i}"
                    k = mid(name)
                    ids.append(k)
                    try:
                        self.paint[k] = m.geom(f"{name}_paint").id
                    except KeyError:
                        pass
                    try:
                        self.bars[k] = (m.geom(f"{name}_bar_l").id, m.geom(f"{name}_bar_r").id)
                    except KeyError:
                        pass
                self.pools[t] = ids
        n_ped = min(self.slots.pedestrians, PED_POOL)
        self.ped_ids = [mid(f"ped{i}") for i in range(n_ped)]
        self.ped_paint = [m.geom(f"ped{i}_shirt").id if self._has_geom(f"ped{i}_shirt") else -1 for i in range(n_ped)]
        self.pax_ids = [mid(f"pax{i}") for i in range(self.slots.passengers)]
        self.taxi_ids = [mid(f"taxi{i}") for i in range(self.slots.taxis)]
        self.prop_pools = {a: [mid(f"prop_{a}_{i}") for i in range(n)] for a, n in PROP_POOLS.items()} if self.slots.props else {}
        self.prop_cols = {k: m.geom(f"prop_{a}_{i}_col").id for a, n in PROP_POOLS.items() for i, k in
                          enumerate(self.prop_pools.get(a, []))}  # fmt: skip
        self.lit = [(mid(f"lit{i}"), m.geom(f"lit{i}").id) for i in range(LIT_LAMPS)] if world.signals else []
        self.water = [(mid(f"water{i}"), m.geom(f"water{i}").id) for i in range(WATER_POOL)] if self.slots.flood else []
        parts = ("foam0", "foam1", "foam2", "plume", "ripple0", "ripple1", "cover") + tuple(f"lump{q}" for q in range(len(BOIL_LUMPS)))
        self.geyser_slots = [(mid(f"geyser{i}"), {p: m.geom(f"geyser{i}_{p}").id for p in parts},
                              np.array([m.geom(f"geyser{i}_p{j}").id for j in range(SPRAY_BLOBS)]),
                              np.array([m.geom(f"geyser{i}_c{j}").id for j in range(CHURN_BLOBS)]))
                             for i in range(GEYSER_POOL)] if self.slots.flood else []  # fmt: skip
        self.wake_slots = [(mid(f"wake{i}"), [m.geom(f"wake{i}_{p}").id for p in ("bow", "l", "r")])
                           for i in range(WAKE_POOL)] if self.slots.flood else []  # fmt: skip
        self._wakes_shown = len(self.wake_slots)
        self._downstream: dict[int, float] = {}  # id(geyser) -> direction the water runs off (rad)
        self.ego_body = m.body("ego").id if self.slots.ego else -1
        self.spray_radius = 35.0  # farther fountains drop spray, foam lumps, ripples and lid (under a pixel at 160x96)
        self._water_pieces: list[tuple] = []
        self._water_key = None
        self._flood_version = -1
        self.head_xy = np.array([sh.lamps[0][:2] for sh in world.signals]) if world.signals else np.zeros((0, 2))
        # geoms of every mocap body, to hide pooled bodies that are not in use
        self._geoms_of: dict[int, tuple[int, np.ndarray]] = {}
        for b in range(m.nbody):
            k = m.body_mocapid[b]
            if k >= 0:
                adr, num = m.body_geomadr[b], m.body_geomnum[b]
                self._geoms_of[k] = (adr, m.geom_group[adr:adr + num].copy())
        self._shown: dict[int, bool] = {}
        self.mat = {name: m.material(name).id for name in
                    ("red_on", "red_off", "yellow_on", "yellow_off", "green_on", "green_off", "bar_red", "bar_blue", "bar_dark")}  # fmt: skip
        self.ground = m.geom("ground_collision").id
        if m.nhfield:  # fill the terrain height field (rows run along +y, as in Terrain.grid)
            _, _, hgt = world.terrain.grid(8.0, HFIELD_PAD)
            top = m.hfield_size[0, 2]
            m.hfield_data[:] = (np.clip(hgt, 0, None) / top).ravel()
        self.sun = m.light("sun").id
        self.head = []  # headlight spot lights removed (see WEATHERS note)
        self._slot_of: dict[int, int] = {}
        self._free: dict[str, list[int]] = {t: list(ids) for t, ids in self.pools.items()}
        self._last_parked_key = None
        self._props_version = -1
        self.weather = WEATHERS["clear"]
        self._pending: list[tuple] = []
        for k in self._geoms_of:
            self._hide(k)

    def _hide(self, k: int) -> None:
        if self._shown.get(k, True):
            adr, groups = self._geoms_of[k]
            self.model.geom_group[adr:adr + len(groups)] = G_OFF
            self.data.mocap_pos[k] = HIDDEN
            self._shown[k] = False

    def _show(self, k: int) -> None:
        if not self._shown.get(k, False):
            adr, groups = self._geoms_of[k]
            self.model.geom_group[adr:adr + len(groups)] = groups
            self._shown[k] = True

    def _has_geom(self, name: str) -> bool:
        try:
            self.model.geom(name)
            return True
        except KeyError:
            return False

    # ------------------------------------------------------------------ weather
    def set_weather(self, name: str) -> Weather:
        w = WEATHERS[name]
        m = self.model
        m.light_diffuse[self.sun] = w.sun
        m.vis.headlight.ambient[:] = w.ambient
        m.vis.headlight.diffuse[:] = np.array(w.sun) * 0.45
        if w.fog is not None:
            m.vis.rgba.fog[:] = (*w.fog, 1.0)
            m.vis.rgba.haze[:] = (*w.fog, 1.0)
        m.vis.map.fogstart, m.vis.map.fogend = w.fog_range
        m.geom_friction[self.ground, 0] = w.friction
        for h in self.head:
            m.light_active[h] = w.headlights
        self.weather = w
        return w

    def scene_option(self) -> mujoco.MjvOption:
        return mujoco.MjvOption()

    # ------------------------------------------------------------------ helpers
    def _place(self, mocap: int, x: float, y: float, yaw: float, length: float = 4.5, width: float = 1.8,
               z_off: float = 0.0) -> None:  # fmt: skip
        if mocap in self._geoms_of:
            self._show(mocap)
        self._pending.append((mocap, x, y, yaw, length, width, z_off))

    def _flush(self) -> None:
        """Set all queued mocap poses at once, standing on the terrain (pitch and roll from slope)."""
        if not self._pending:
            return
        a = np.array(self._pending, float)
        self._pending = []
        k = a[:, 0].astype(int)
        x, y, yaw, L, W, zoff = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]
        H = self.world.terrain
        if H.cfg.amplitude > 0:
            c, s = np.cos(yaw), np.sin(yaw)
            px = np.concatenate([x + c * L / 2, x - c * L / 2, x - s * W / 2, x + s * W / 2])
            py = np.concatenate([y + s * L / 2, y - s * L / 2, y + c * W / 2, y - c * W / 2])
            zf, zb, zl, zr = np.split(H.fast_height(px, py), 4)
            z = (zf + zb + zl + zr) / 4
            pitch = np.arctan2(zb - zf, L)
            roll = np.arctan2(zl - zr, W)
        else:
            z = pitch = roll = np.zeros(len(k))
        self.data.mocap_pos[k] = np.column_stack([x, y, z + zoff])
        for i in range(len(k)):
            self.data.mocap_quat[k[i]] = ypr_quat(yaw[i], pitch[i], roll[i])

    # ------------------------------------------------------------------ syncing
    def sync(self, sim, requests=(), taxi_vehicles=(), incidents=None) -> None:
        m, d = self.model, self.data
        t = sim.time
        # parked cars near the focus point
        if self.parked_pool and len(self.spot_xy):
            fx, fy = self.focus if self.focus is not None else self.spot_xy.mean(0)
            key = (round(fx / 10), round(fy / 10), int(sim.time // 5))
            if key != self._last_parked_key:
                self._last_parked_key = key
                d2 = (self.spot_xy[:, 0] - fx) ** 2 + (self.spot_xy[:, 1] - fy) ** 2
                near = np.flatnonzero((d2 < self.parked_radius**2) & (sim.spot_state == PARKED))
                near = near[np.argsort(d2[near])]
                used = {t: 0 for t in self.parked_pool}
                for sid in near:
                    ptype = sim.spot_type[sid]
                    pool = self.parked_pool.get(ptype)
                    if pool is None or used[ptype] >= len(pool):
                        continue
                    k, paint = pool[used[ptype]]
                    used[ptype] += 1
                    x, y, h = sim.net.spots[sid].pose
                    vt = TYPES[ptype]
                    self._place(k, x, y, h, vt.length, vt.width)
                    if paint >= 0:
                        m.geom_rgba[paint, :3] = sim.spot_color[sid]
                for ptype, pool in self.parked_pool.items():
                    for k, _ in pool[used[ptype]:]:
                        self._hide(k)
        # background traffic
        live = {v.id: v for v in sim.vehicles.values() if v.kind == "npc"}
        for vid in list(self._slot_of):
            if vid not in live:
                k = self._slot_of.pop(vid)
                self._hide(k)
                for t_name, ids in self.pools.items():
                    if k in ids:
                        self._free[t_name].append(k)
        flash = int(t * 3) % 2 == 0
        for vid, v in live.items():
            if vid not in self._slot_of:
                pool = self._free.get(v.vtype) or self._free.get("sedan")
                if not pool:
                    continue
                k = pool.pop()
                self._slot_of[vid] = k
                if k in self.paint:
                    m.geom_rgba[self.paint[k], :3] = v.color
            k = self._slot_of[vid]
            x, y, h = sim.pose(v)
            vt = TYPES.get(v.vtype)
            self._place(k, x, y, h, vt.length if vt else 4.5, vt.width if vt else 1.8, sim.elevation(v))
            if k in self.bars:
                left, right = self.bars[k]
                on = v.emergency
                m.geom_matid[left] = self.mat["bar_red"] if on and flash else self.mat["bar_dark"]
                m.geom_matid[right] = self.mat["bar_blue"] if on and not flash else self.mat["bar_dark"]
        for i, v in enumerate(taxi_vehicles):
            if i < len(self.taxi_ids):
                x, y, h = sim.pose(v)
                self._place(self.taxi_ids[i], x, y, h, 4.6, 1.85)
        # pedestrians (the nearest ones)
        fx, fy = self.focus if self.focus is not None else (self.spot_xy.mean(0) if len(self.spot_xy) else (0.0, 0.0))
        pos = [(sim.peds.position(p), p) for p in sim.peds.peds]
        pos.sort(key=lambda q: (q[0][0] - fx) ** 2 + (q[0][1] - fy) ** 2)
        for i, k in enumerate(self.ped_ids):
            if i < len(pos):
                (x, y, h), p = pos[i]
                on_road = p.state == 2
                self._place(k, x, y, h, 0.4, 0.4, 0.0 if on_road else 0.2)
                if self.ped_paint[i] >= 0:
                    m.geom_rgba[self.ped_paint[i], :3] = p.shirt
            else:
                self._hide(k)
        # waiting passengers (taxi env)
        waiting = [r for r in requests if getattr(r, "picked_at", None) is None][: len(self.pax_ids)]
        for i, k in enumerate(self.pax_ids):
            if i < len(waiting):
                r = waiting[i]
                lane = sim.net.lanes[sim.net.dedges[r.origin[0]].drive[0]]
                x, y, h = lane.path.pose_at(r.origin[1])
                off = sim.net.dedges[r.origin[0]].cls.half_width - lane.offset + 1.2
                self._place(k, x + math.sin(h) * off, y - math.cos(h) * off, h, 0.4, 0.4, 0.2)
            else:
                self._hide(k)
        # construction / crash props
        if incidents is not None and incidents.version != self._props_version:
            self._props_version = incidents.version
            used = {a: 0 for a in self.prop_pools}
            for asset, x, y, yaw in incidents.props:
                pool = self.prop_pools.get(asset)
                if pool is None or used[asset] >= len(pool):
                    continue
                k = pool[used[asset]]
                used[asset] += 1
                self._place(k, x, y, yaw, 0.5, 0.5)
            for asset, pool in self.prop_pools.items():
                for k in pool[used[asset]:]:
                    self._hide(k)
        # floods: standing water and manhole fountains near the focus point
        if self.water:
            self._sync_flood(sim, fx, fy)
        # traffic lights: light the lamp of the current state on the nearest signal heads
        if self.lit:
            net = sim.net
            blink = int(t * 1.5) % 2 == 0
            d2 = (self.head_xy[:, 0] - fx) ** 2 + (self.head_xy[:, 1] - fy) ** 2
            order = np.argsort(d2)[: len(self.lit)]
            used = 0
            for hi in order:
                sh = self.world.signals[hi]
                ctl = net.nodes[sh.node].control
                if ctl.outage:
                    if not blink:
                        continue
                    idx, mat = 0, "red_on"
                else:
                    st = ctl.state(sh.de_in, t)
                    idx, mat = {"R": (0, "red_on"), "Y": (1, "yellow_on"), "G": (2, "green_on")}[st]
                k, g = self.lit[used]
                used += 1
                self._show(k)
                d.mocap_pos[k] = np.add(sh.lamps[idx], (0.014 * math.cos(sh.yaw), 0.014 * math.sin(sh.yaw), 0.0))
                d.mocap_quat[k] = lens_quat(sh.yaw)
                m.geom_matid[g] = self.mat[mat]
            for k, _ in self.lit[used:]:
                self._hide(k)
        self._flush()
        mujoco.mj_kinematics(m, d)


    def _sync_flood(self, sim, fx: float, fy: float) -> None:
        m, flood = self.model, sim.flood
        if flood.version != self._flood_version:
            self._flood_version = flood.version
            self._water_key = None
            pieces = []
            for lane_id, puddles in flood.puddles.items():
                lane = sim.net.lanes[lane_id]
                for p in puddles:
                    n = max(1, math.ceil((p.s1 - p.s0) / 6.0))
                    ds = (p.s1 - p.s0) / n
                    k = min(p.depth / 0.4, 1.0)  # deeper water: darker, muddier, less see-through
                    rgba = (0.46 - 0.24 * k, 0.40 - 0.22 * k, 0.31 - 0.18 * k, 0.5 + 0.45 * k)  # streaks: the texture
                    for j in range(n):
                        x, y, h = lane.path.pose_at(p.s0 + (j + 0.5) * ds)
                        pieces.append((x, y, h, ds + 0.06, lane.width + 0.02, rgba))  # barely overlapping: no dark seams
            self._water_pieces = pieces
        key = (round(fx / 10), round(fy / 10), self._flood_version)
        if key != self._water_key:
            self._water_key = key
            near = sorted(self._water_pieces, key=lambda q: (q[0] - fx) ** 2 + (q[1] - fy) ** 2)[: len(self.water)]
            for (k, g), (x, y, h, length, width, rgba) in zip(self.water, near):
                m.geom_size[g] = (length / 2, width / 2, 0.02)
                m.geom_rgba[g] = rgba
                self._place(k, x, y, h, length, width, 0.085)
            for k, _ in self.water[len(near):]:
                self._hide(k)
        t = sim.time
        if flood.version != self._flood_version or len(self._downstream) != len(flood.geysers):
            self._downstream = {id(g): self._runoff(sim, g) for g in flood.geysers}
        geysers = sorted(flood.geysers, key=lambda g: (g.x - fx) ** 2 + (g.y - fy) ** 2)[: len(self.geyser_slots)]
        for (k, gid, spray, churn), g in zip(self.geyser_slots, geysers):
            self._place(k, g.x, g.y, self._downstream.get(id(g), 0.0), 0.5, 0.5, 0.0)  # shows the body if it was hidden
            self._draw_fountain(g, t, gid, spray, churn, near=(g.x - fx) ** 2 + (g.y - fy) ** 2 < self.spray_radius**2)
        for k, *_ in self.geyser_slots[len(geysers):]:
            self._hide(k)
        self._sync_wakes(sim, fx, fy)

    def _runoff(self, sim, g) -> float:
        """Heading (rad) of the water running off a fountain: along its lane, downhill."""
        lane = sim.net.lanes[g.lane]
        x, y, h = lane.path.pose_at(g.s)
        ahead = lane.path.pose_at(min(g.s + 8.0, lane.length))
        behind = lane.path.pose_at(max(g.s - 8.0, 0.0))
        height = self.world.terrain.height
        return h if float(height(ahead[0], ahead[1])) <= float(height(behind[0], behind[1])) else h + math.pi

    def _draw_fountain(self, g, t: float, gid: dict, spray: np.ndarray, churn: np.ndarray, near: bool) -> None:
        """Pose and size every part of one fountain for time ``t`` (manhole frame: z up from the
        ground, +x downstream). A low churning boil, as the Oak Street fountains: lumps of foam that
        rise and fall with the jet, white water around them, foam carried away on the current."""
        m = self.model
        h = g.jet(t)
        surf = 0.105  # water surface above the ground
        R = g.foam_radius
        ph = g.phase
        b = lambda w, k=1.0: 1.0 + 0.07 * math.sin(w * t + k * ph)  # noqa: E731  (breathing)
        m.geom_size[gid["foam0"]] = (R * b(1.9), 0.85 * R * b(2.3, 2.0), 0.012)
        m.geom_size[gid["foam1"]] = (0.8 * R * b(1.4, 3.0), 0.55 * R, 0.012)
        m.geom_pos[gid["foam1"], :2] = (0.55 * R, 0.3 * R)
        m.geom_size[gid["foam2"]] = (0.7 * R * b(1.7, 1.5), 0.5 * R, 0.012)
        m.geom_pos[gid["foam2"], :2] = (-0.45 * R, -0.35 * R)
        m.geom_size[gid["plume"]] = (1.6 * R, 0.45 * R * b(1.1), 0.01)
        m.geom_pos[gid["plume"], 0] = 1.5 * R
        for i in (0, 1):  # rings running outward from the boil and fading
            f = (0.5 * t + 0.5 * i + ph) % 1.0
            r = R * (0.9 + 1.5 * f)
            m.geom_size[gid[f"ripple{i}"]] = (r, r, 0.006)
            m.geom_rgba[gid[f"ripple{i}"], 3] = 0.35 * (1.0 - f)
        W = 0.35 + 0.8 * g.height  # the boil is 2-3x as wide as it is tall
        for q, (ox, oy, sx, sy, frac, _) in enumerate(BOIL_LUMPS):
            gi = gid[f"lump{q}"]
            if q == 0:  # the mound over the manhole rises and falls with the jet
                hz, wob = max(h, 0.12), b(2.9)
            else:  # the lumps around it churn on their own beat
                hz = frac * h * (0.75 + 0.35 * math.sin((2.1 + 0.37 * q) * t + 1.9 * q + ph))
                wob = b(1.6 + 0.3 * q, q)
            m.geom_size[gi] = (sx * W * wob, sy * W / wob, max(hz, 0.05))
            m.geom_pos[gi] = (ox * W, oy * W, surf - 0.03)
        m.geom_pos[gid["cover"], 2] = 0.16 + 0.03 * math.sin(5.0 * t + ph)  # the lid rocks in the outflow
        detail = [gid[p] for p in ("foam1", "foam2", "ripple0", "ripple1", "cover")]
        m.geom_group[detail] = G_PROPS if near else G_OFF
        if near:
            sp = g.spray(t, len(spray))
            m.geom_pos[spray] = sp[:, :3] + (0.0, 0.0, surf)
            m.geom_size[spray, 0] = sp[:, 3]
            m.geom_rgba[spray, 3] = sp[:, 4]
            m.geom_group[spray] = np.where(sp[:, 4] > 0.02, G_PROPS, G_OFF)  # fallen blobs are not drawn
            c = g.churn(t, len(churn))
            m.geom_pos[churn] = np.column_stack([c[:, 0], c[:, 1], surf + 0.005 + c[:, 4]])
            m.geom_size[churn] = np.column_stack([c[:, 2], 0.65 * c[:, 2], 0.3 * c[:, 2]])
            m.geom_quat[churn] = np.column_stack([np.cos(c[:, 3] / 2), np.zeros(len(c)), np.zeros(len(c)), np.sin(c[:, 3] / 2)])
            m.geom_rgba[churn, 3] = c[:, 5]
            m.geom_group[churn] = G_PROPS
        else:
            m.geom_group[spray] = G_OFF
            m.geom_group[churn] = G_OFF

    def _sync_wakes(self, sim, fx: float, fy: float) -> None:
        """Bow waves ahead of the cars driving through water nearest the focus: bigger with speed
        and depth (a car at walking pace barely makes one)."""
        flood, m = sim.flood, self.model
        cars = []
        for lane_id in flood.puddles:
            for v in sim.lane_veh[lane_id]:
                if v.v < 1.0 or v.state != "drive":
                    continue
                depth = flood.depth(lane_id, v.s)
                if depth < 0.02:
                    continue
                if v.kind == "ego" and self.ego_body >= 0:  # the simulated car, not its lane projection
                    x, y = self.data.xpos[self.ego_body, :2]
                    r = self.data.xmat[self.ego_body]
                    h = math.atan2(r[3], r[0])
                else:
                    x, y, h = sim.pose(v)
                cars.append(((x - fx) ** 2 + (y - fy) ** 2, x, y, h, v, depth))
        cars.sort(key=lambda c: c[0])
        n = min(len(cars), len(self.wake_slots))
        for (k, (bow, left, right)), (_, x, y, h, v, depth) in zip(self.wake_slots, cars[:n]):
            a = min(v.v / 5.0, 1.0) * min(depth / 0.1, 1.0)
            ahead = v.length / 2 + 0.15
            self._place(k, x + math.cos(h) * ahead, y + math.sin(h) * ahead, h, 1.0, 2.0, 0.0)
            m.geom_size[bow] = (0.25 + 0.35 * a, 0.85 + 0.3 * a, 0.05 + 0.18 * a)
            for g, side in ((left, 1.0), (right, -1.0)):
                m.geom_size[g] = (0.6 + 0.8 * a, 0.12 + 0.14 * a, 0.03 + 0.07 * a)
                m.geom_pos[g] = (-0.8 - 0.5 * a, side * (0.95 + 0.15 * a), 0.1)
            m.geom_rgba[[bow, left, right], 3] = (0.7 + 0.3 * a, 0.55 + 0.4 * a, 0.55 + 0.4 * a)
        for k, _ in self.wake_slots[n:self._wakes_shown]:
            self._hide(k)
        self._wakes_shown = n


class VideoWriter:
    """Pipe RGB frames into ffmpeg (H.264 mp4); falls back to PNG frames without ffmpeg."""

    def __init__(self, path: str, width: int, height: int, fps: int = 20) -> None:
        self.path = path
        self.ffmpeg = shutil.which("ffmpeg")
        self.n = 0
        if self.ffmpeg:
            self.proc = subprocess.Popen(
                [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                 "yuv420p", "-crf", "22", path],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        else:
            self.dir = os.path.splitext(path)[0] + "_frames"
            os.makedirs(self.dir, exist_ok=True)

    def add(self, frame: np.ndarray) -> None:
        if self.ffmpeg:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            from PIL import Image

            Image.fromarray(frame).save(os.path.join(self.dir, f"{self.n:05d}.png"))
        self.n += 1

    def close(self) -> None:
        if self.ffmpeg:
            self.proc.stdin.close()
            self.proc.wait()


class ChaseCamera:
    """Smoothed chase camera behind a car, or a fixed view."""

    def __init__(self, distance: float = 28.0, elevation: float = -22.0, smooth: float = 0.15) -> None:
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.distance, self.elevation, self.smooth = distance, elevation, smooth
        self._az: float | None = None
        self._look: np.ndarray | None = None

    def follow(self, x: float, y: float, yaw: float, z: float = 0.0) -> mujoco.MjvCamera:
        target_az = math.degrees(yaw)
        if self._az is None:
            self._az, self._look = target_az, np.array([x, y, z + 1.0])
        diff = (target_az - self._az + 180) % 360 - 180
        self._az += diff * self.smooth
        self._look += (np.array([x, y, z + 1.0]) - self._look) * min(1.0, self.smooth * 3)
        self.cam.lookat[:] = self._look
        self.cam.azimuth, self.cam.elevation, self.cam.distance = self._az, self.elevation, self.distance
        return self.cam

    def fixed(self, look, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
        self.cam.lookat[:] = look
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        return self.cam
