"""End-to-end, camera-only driving environment (Gymnasium API).

Observation (what the policy sees):
    images   uint8 (n_cameras, H, W, 3) from the Tesla-like rig (default 4 of the 8 cameras)
    speed    m/s, rpm / 1000, gear one-hot (R N 1-5), current steering angle
    command  one-hot: follow / left / right / straight / uturn / arrive, plus distance to it
No lane positions, maps or object lists: perception is up to the policy.

Action (direct control, no speed set-points):
    {"control": Box([-1, 0, 0], [1, 1, 1]) = steer, throttle, brake,  "gear": Discrete(7) = R N 1 2 3 4 5}

Each step = 0.1 s: traffic, pedestrians and incidents advance, then 50 MuJoCo physics steps of
the ego car (drivetrain, tyres, slopes, weather friction, standing water). Episodes end on
arrival, a collision, leaving the road for 2 s, a flooded engine, getting stuck for 60 s, or
the time limit. ``info["privileged"]`` carries the expert's action and the infractions for
training/eval.

Floods (rain only, see ``traffic/flood.py``): standing water drags on the car, makes it
aquaplane above wading speed and kills the engine when deeper than the air intake; manhole
fountains shove the car and are penalised like a minor collision; and stopping in the water
or anywhere traffic could flow ("blocking", the failure of an automated car that freezes in the
one passable lane) is penalised too. ``flood_share`` makes a share of episodes rainy with a
flood on the route; ``reset(options={"flood": True})`` forces one.
"""

from __future__ import annotations

import math
import tempfile

import mujoco
import numpy as np
import shapely

from ..assets import AssetLibrary
from ..backends.mujoco.runtime import WEATHERS, MujocoCity
from ..backends.mujoco.scene import VehicleSlots
from ..backends.mujoco.vehicle import GEARS, EgoCar
from ..config import SimConfig
from ..geometry import Polyline
from ..traffic.demand import demand_weights
from ..traffic.events import IncidentManager
from ..traffic.flood import DEEP, GEYSER_RADIUS, STALL, WADE_SPEED, box_distance
from ..traffic.sim import LANE, TrafficSim
from ..world import World, build_world
from .cameras import RIG, cameras_xml, fovy
from .ego import EgoTracker
from .expert import ExpertDriver

COMMANDS = ("follow", "left", "right", "straight", "uturn", "arrive")
DEFAULT_CAMERAS = ("front_main", "pillar_left", "pillar_right", "rear")
CONTROL_AHEAD = ("none", "green", "yellow", "red", "stop")  # labels of ``DrivingEnv.control_ahead``
NO_ROUTE = 1e4  # "remaining distance" when no route to the destination exists
# Route preview (what a navigation map shows): points of the planned path this many metres ahead of
# the point nearest the front bumper, in the car's frame (forward, left) / ROUTE_SCALE. They follow
# the command one-hot and the distance to the junction in ``obs["command"]``.
ROUTE_AHEAD = (2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0)
ROUTE_SCALE = 20.0
EGO_LENGTH = 4.6  # m (EgoTracker's): the preview starts at the front bumper
N_CMD = len(COMMANDS) + 1  # command one-hot + distance: what the command vector held before the preview
CMD_DIM = N_CMD + 2 * len(ROUTE_AHEAD)
WEATHER_P = {"clear": 0.4, "overcast": 0.15, "dusk": 0.12, "night": 0.13, "rain": 0.12, "fog": 0.08}
# Each penalty outweighs the time that breaking the rule saves: a full stop at a stop sign delays
# ~3 reward of progress, waiting out a red light up to ~9 (gamma 0.99), creeping through a
# flood instead of racing up to ~3, a lane change around a fountain nothing.
PENALTIES = {"collision": 20.0, "red_light": 10.0, "stop_sign": 5.0, "wrong_way": 0.5, "off_road": 0.3,
             "speeding": 0.05, "route_deviation": 0.5, "geyser": 10.0, "deep_water": 3.0, "blocking": 1.0}  # fmt: skip
FLOODED_PENALTY = 20.0  # engine drowned: the car is out, like a crash
WATER_SPEED_COST = 0.02  # per step and m/s above wading speed in standing water
BLOCK_GRACE = 5.0  # seconds stopped without a reason before it counts as blocking


class DrivingEnv:
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, cfg: SimConfig | None = None, world: World | None = None, cameras=DEFAULT_CAMERAS,
                 image_size: tuple[int, int] = (160, 96), weather: str | None = None, incidents: bool = True,
                 max_seconds: float = 240.0, route_m: tuple[float, float] = (500.0, 1400.0),
                 out_dir: str | None = None, assets: AssetLibrary | None = None, seed: int = 0,
                 shadows: bool = False, floods: bool = True, flood_share: float = 0.0) -> None:  # fmt: skip
        self.cfg = cfg or SimConfig()
        self.world = world or build_world(self.cfg)
        self.cameras = tuple(cameras)
        self.image_size = image_size
        self.fixed_weather = weather
        self.max_seconds = max_seconds
        self.shadows = shadows
        self.route_m = route_m
        self.flood_share = flood_share  # share of episodes that are rainy with a flood on the route
        self.dt = 0.1
        self.substeps = 50
        self.sim = TrafficSim(self.world.net, self.cfg, demand_weights(self.world), seed=seed)
        self.sim.height = self.world.terrain.height
        self.incidents = IncidentManager(self.sim, seed, floods=floods) if incidents else None
        self.sim.incidents = self.incidents
        self.tracker = EgoTracker(self.sim, EGO_LENGTH)
        road = self.world.roads
        shapely.prepare(road)
        self.tracker.road = road
        out_dir = out_dir or tempfile.mkdtemp(prefix="metatraffic3d_")
        slots = VehicleSlots(parked=True, pedestrians=self.cfg.traffic.num_pedestrians, props=True, ego=True,
                             ego_cameras=cameras_xml("ego"), spot_types=self.sim.spot_type, flood=floods)  # fmt: skip
        self.city = MujocoCity(self.world, out_dir, npc=self.cfg.traffic.num_npc + 10, slots=slots, assets=assets)
        self.model, self.data = self.city.model, self.city.data
        self.car = EgoCar(self.model, self.data)
        m = self.model  # static geoms the tyres can touch: the ground and the highway deck
        self._road_geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and (m.geom_contype[i] & 1)]
        self.expert = ExpertDriver(self.tracker)
        w, h = image_size
        self.renderer = mujoco.Renderer(self.model, h, w, max_geom=60000)
        for name, spec in RIG.items():
            self.model.cam_fovy[self.model.camera(f"ego_{name}").id] = fovy(spec.hfov, w / h)
        self.rng = np.random.default_rng(seed)
        self._geom_kind = self._classify_geoms()
        self.episode = 0

    # ------------------------------------------------------------------ spaces
    @property
    def observation_space(self):
        from gymnasium import spaces

        w, h = self.image_size
        return spaces.Dict({
            "images": spaces.Box(0, 255, (len(self.cameras), h, w, 3), np.uint8),
            "state": spaces.Box(-np.inf, np.inf, (12,), np.float32),
            "command": spaces.Box(-np.inf, np.inf, (CMD_DIM,), np.float32),
            "lanes": spaces.Box(0, 1, (2,), np.float32),
            "guided": spaces.Box(0, 1, (1,), np.float32),
        })  # fmt: skip

    @property
    def action_space(self):
        from gymnasium import spaces

        return spaces.Dict({"control": spaces.Box(np.array([-1, 0, 0], np.float32), np.array([1, 1, 1], np.float32)),
                            "gear": spaces.Discrete(len(GEARS))})  # fmt: skip

    def _classify_geoms(self) -> dict[int, str]:
        kinds = {}
        m = self.model
        for i in range(m.ngeom):
            n = m.geom(i).name
            if n.startswith("npc_"):
                kinds[i] = "vehicle"
            elif n.startswith("ped"):
                kinds[i] = "pedestrian"
            elif n.startswith("parked_"):
                kinds[i] = "parked_car"
            elif n.startswith("prop_"):
                kinds[i] = "construction"
        return kinds

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        seed = int(self.rng.integers(2**31))
        options = options or {}
        weather = options.get("weather") or self.fixed_weather or str(
            self.rng.choice(list(WEATHER_P), p=list(WEATHER_P.values())))  # fmt: skip
        flood = options.get("flood")
        if flood is None:
            flood = self.flood_share > 0 and bool(self.rng.random() < self.flood_share)
        flood = bool(flood) and self.incidents is not None and self.incidents.floods
        if flood:
            weather = "rain"  # cloudbursts flood streets
        sim = self.sim
        sim.reset(seed=seed)
        sim.set_weather(weather)  # before the incidents: rain floods streets
        if self.incidents is not None:
            self.incidents.reset(seed)
        self.city.set_weather(weather)
        flags = self.renderer.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_FOG] = WEATHERS[weather].fog is not None
        flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = weather not in ("night",)
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.shadows and weather in ("clear", "dusk")
        for _ in range(int(options.get("warmup", 20))):  # let traffic settle a little
            sim.step(1.0)
        self.scenario = "standard"
        if flood:  # start near the beginning of a street that can flood, and flood it ahead
            starts = [d for d in sim.router.ids if self.incidents.floodable(self.world.net.dedges[d])]
            for _ in range(30 if starts else 0):
                lane_id, s, dest = self._pick_route(starts)
                if self.incidents.flood_on_route(self._route_path(lane_id, dest), lane_id, s) is not None:
                    self.scenario = "flood"
                    break
        if self.scenario != "flood":
            lane_id, s, dest = self._pick_route()
        v = self.tracker.spawn(lane_id, s, dest)
        x, y, h = self.tracker.pose_on_lane(lane_id, s)
        mujoco.mj_resetData(self.model, self.data)
        self.city.sync(sim, incidents=self.incidents)
        H = self.world.terrain
        lz = self.world.net.lane_z(lane_id, max(s - 2.3, 0.0))
        c, sn = math.cos(h), math.sin(h)
        zf = float(H.height(x + 1.4 * c, y + 1.4 * sn))
        zb = float(H.height(x - 1.4 * c, y - 1.4 * sn))
        zl = float(H.height(x - 0.8 * sn, y + 0.8 * c))
        zr = float(H.height(x + 0.8 * sn, y - 0.8 * c))
        pitch = math.atan2(zb - zf, 2.8) if lz == 0 else 0.0  # on the ground, sit on the slope
        roll = math.atan2(zl - zr, 1.6) if lz == 0 else 0.0
        self.car.place(x, y, max(zf, zb, zl, zr) + lz, h, speed=0.0, pitch=pitch, roll=roll)
        self.mu = WEATHERS[weather].friction
        self.car.set_friction(self.mu, self._road_geoms)  # the weather's grip, on tyres and road alike
        mujoco.mj_forward(self.model, self.data)
        self.car.act(0.0, 0.0, 1.0, "1")
        for _ in range(250):  # settle onto the ground with the brakes on
            self.car.apply(0.002)
            mujoco.mj_step(self.model, self.data)
        self.expert.reset()
        self._steps = 0
        self._expert_cache = None
        self.t0 = sim.time
        self.offroad_time = 0.0
        self.weather = weather
        self.episode += 1
        self._prev_remaining = self._route_m = self._remaining()
        self._prev_hits: set[str] = set()
        self.depth = 0.0
        self._in_deep = False
        self._geysers_touched: set[int] = set()
        self.block_time = 0.0
        self.blocking_s = 0.0
        self.induced_delay = 0.0
        self.ego_vehicle = v
        return self._observe(), self._info(None)

    def _route_path(self, lane_id: int, dest: tuple[int, float]) -> list[int]:
        """Streets the ego will drive from ``lane_id`` to ``dest`` (as the simulation plans it)."""
        net, r = self.world.net, self.sim.router
        dest_de, dest_s = dest
        length = max(net.lanes[net.dedges[dest_de].drive[0]].length, 1e-3)
        return r.path(net.lanes[lane_id].dedge, r.cost_to_go(dest_de, min(dest_s / length, 1.0)), dest_de, max_len=200)

    def _pick_route(self, starts: list[int] | None = None):
        """Start lane, position and destination. ``starts``: streets to start on, any lane, near
        the beginning (the flood scenario floods the street ahead)."""
        sim, net = self.sim, self.world.net
        for _ in range(200):
            de = net.dedges[int(self.rng.choice(starts or sim.router.ids))]
            lane = net.lanes[de.drive[int(self.rng.integers(len(de.drive))) if starts else 0]]
            if lane.length < 45 or de.id in sim.closed_dedges or lane.id in sim.static_blocks:
                continue
            s = float(self.rng.uniform(12.0, min(30.0, lane.length - 20.0) if starts else lane.length - 20.0))
            if not sim._gap_for_pullout(lane.id, s - 2.3, 4.6):
                continue
            x, y, _ = lane.path.pose_at(s)
            for _ in range(20):
                dest = sim.random_kerb_point(self.rng)
                d = math.dist((x, y), net.lanes[net.dedges[dest[0]].drive[0]].path.point_at(dest[1]))
                if self.route_m[0] * 0.6 <= d <= self.route_m[1] and dest[0] != de.id:
                    return lane.id, s, dest
        raise RuntimeError("could not find an ego route")

    def _remaining(self) -> float:
        """Route length left (metres) along the planned streets."""
        v, net, r = self.tracker.veh, self.world.net, self.sim.router
        if v is None or v.dest is None:
            return 0.0
        if v.on == 0:
            de, s = net.lanes[v.elem].dedge, v.s
        else:
            de, s = net.lanes[net.connectors[v.elem].to_lane].dedge, 0.0
        dest_de, dest_s = v.dest
        if de == dest_de and s <= dest_s:
            return dest_s - s
        ctg = self.sim.ctg(v)
        path = r.path(de, ctg, dest_de, max_len=200)
        if path[-1] != dest_de:
            return NO_ROUTE
        total = r.length[r.index[de]] - s + sum(r.length[r.index[d]] for d in path[1:-1]) + dest_s
        return float(total)

    # ------------------------------------------------------------------ step
    def expert_action(self) -> dict:
        """The expert's action for the current state (computed once per step, then cached)."""
        if self._expert_cache is not None and self._expert_cache[0] == self._steps:
            return self._expert_cache[1]
        st = self.car.state(self.dt)
        steer, throttle, brake, gear = self.expert.act(st, self.dt)
        # "speed": the target speed behind the pedals (see control.py), a label for agents that set one;
        # "route": the path it steers by, as the route preview shows the planned one (it leaves the
        # preview's lane to get round a fountain, a closure or deep water: a label for a lane decision)
        v = self.tracker.veh
        on = v is not None and not v.removed and v.state == "drive"
        route = self.path_preview(self.expert.last_path, st) if on else np.zeros(2 * len(ROUTE_AHEAD), np.float32)
        act = {"control": np.array([steer, throttle, brake], np.float32), "gear": gear, "speed": self.expert.v_ref,
               "route": route}
        self._expert_cache = (self._steps, act)
        return act

    def control_ahead(self, within: float = 40.0) -> tuple[int, float]:
        """What the next junction asks of the ego (privileged; a training label for agents that must
        see it): ``CONTROL_AHEAD`` index (none, green, yellow, red, stop) and the metres to its stop
        line. Signals out of order count as stops; nothing within ``within`` m counts as none."""
        v, net = self.tracker.veh, self.sim.net
        if v is None or v.on != LANE:
            return 0, within
        lane = net.lanes[v.elem]
        dist = lane.length - v.s
        ctl = net.nodes[net.dedges[lane.dedge].end].control
        if ctl is None or dist > within or not lane.out_conns:
            return 0, min(dist, within)
        if ctl.kind == "signal" and not ctl.outage:
            return 1 + "GYR".index(ctl.state(lane.dedge, self.sim.time)), dist
        return (4, dist) if ctl.must_stop(lane.dedge) else (0, dist)

    def step(self, action: dict):
        sim = self.sim
        expert = self.expert_action()  # label for imitation, computed before acting
        self._steps += 1
        sim.step(self.dt)
        st0 = self.car.state(self.dt)
        self.city.focus = (st0.x, st0.y)
        self.city.sync(sim, incidents=self.incidents)
        steer, throttle, brake = np.asarray(action["control"], float)
        self.car.act(steer, throttle, brake, int(action["gear"]))
        self._water_physics(st0)
        hits = set()
        for _ in range(self.substeps):
            self.car.apply(0.002)
            mujoco.mj_step(self.model, self.data)
            for g in self.car.collisions():
                if g in self._geom_kind:
                    hits.add(self._geom_kind[g])
        st = self.car.state(self.dt)
        z_rel = st.z - float(self.world.terrain.height(st.x, st.y))
        self.tracker.update(st.x, st.y, st.yaw, st.speed, self.dt, z_rel)
        tr = self.tracker
        for kind in hits - self._prev_hits:  # one collision per contact, not one per step of it
            tr.inf.add("collision", sim.time, with_=kind)
        self._prev_hits = hits
        # Progress along the route. A wrong turn lengthens the route left, and that is charged in
        # full (up to 100 m): capped at 5 m it would cost almost nothing. Gains are capped at 5 m
        # per step (more than the car can drive) against jumps when it is re-matched to a lane.
        # Where no route exists the last known distance is kept, so a detour is charged on return.
        remaining = self._remaining()
        self._prev_remaining = remaining  # what the evaluation scores (no route left = 0 completion)
        progress = 0.0
        if remaining < NO_ROUTE:
            progress = float(np.clip(self._route_m - remaining, -100.0, 5.0))
            self._route_m = remaining
        self.offroad_time = self.offroad_time + self.dt if getattr(tr, "offroad", False) else 0.0
        reward = 0.1 * progress - 0.001 * abs(st.accel) - 0.002 * abs(st.yaw_rate)
        reward -= self._flood_checks(st)
        recent = [e for e in tr.inf.events if e["t"] >= sim.time - self.dt + 1e-6]
        reward -= sum(PENALTIES.get(e["kind"], 0.0) for e in recent)
        terminated, truncated, reason = False, False, None
        if tr.ctrl.arrived:
            terminated, reason = True, "arrived"
            reward += 10.0
        elif hits & {"vehicle", "pedestrian", "parked_car"}:
            terminated, reason = True, "collision"
        elif self.car.engine_dead:
            terminated, reason = True, "flooded"
            reward -= FLOODED_PENALTY
        elif self.offroad_time >= 2.0:
            terminated, reason = True, "off_road"
        elif tr.veh.still > 60.0:
            truncated, reason = True, "stuck"
        elif sim.time - self.t0 >= self.max_seconds:
            truncated, reason = True, "timeout"
        info = self._info(expert)
        info["reason"] = reason
        return self._observe(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ floods
    def _water_physics(self, st) -> None:
        """Water drag, aquaplaning and fountain pushes for the coming physics steps."""
        car, flood = self.car, self.sim.flood
        car.water_depth = self.depth
        car.ground_z = float(self.world.terrain.height(st.x, st.y))
        mu = self.mu
        if self.depth > 0.02 and abs(st.speed) > 8.0:  # aquaplaning: the tyres lose the road
            mu *= float(np.clip(1.0 - (abs(st.speed) - 8.0) / 12.0, 0.3, 1.0))
        car.set_friction(mu, self._road_geoms)
        car.push[:] = 0.0
        if not flood.geysers:
            return
        d, g = flood.nearest_geyser(st.x, st.y)
        if g is None or d > GEYSER_RADIUS + 4.0:
            return
        dist = box_distance(g.x, g.y, st.x, st.y, st.yaw, self.tracker.length, 1.85)
        if dist < GEYSER_RADIUS:  # the jet's momentum flux lifts the car and the spray shoves it aside
            f = g.thrust(self.sim.time) * float(np.clip(1.0 - dist / GEYSER_RADIUS, 0.0, 1.0))
            ax, ay = st.x - g.x, st.y - g.y
            n = math.hypot(ax, ay) or 1.0
            car.push[:3] = (0.3 * f * ax / n, 0.3 * f * ay / n, f)
            car.push[5] = 0.2 * f * (1 if math.sin(3.1 * self.sim.time + g.phase) > 0 else -1)

    def _flood_checks(self, st) -> float:
        """Water depth, fountain contact, deep water, wading speed and blocking; returns a cost."""
        sim, tr, flood = self.sim, self.tracker, self.sim.flood
        v, t = tr.veh, sim.time
        cost = 0.0
        self.depth = 0.0
        if flood and v.on == LANE:
            self.depth = flood.depth(v.elem, v.s - tr.length / 2)
        if flood.geysers:
            touched = {id(g) for g in flood.geysers
                       if box_distance(g.x, g.y, st.x, st.y, st.yaw, tr.length, 1.85) < GEYSER_RADIUS}  # fmt: skip
            if touched - self._geysers_touched:
                tr.inf.add("geyser", t)
            self._geysers_touched = touched
        deep = self.depth >= DEEP
        if deep and not self._in_deep:
            tr.inf.add("deep_water", t, depth=round(self.depth, 2))
        self._in_deep = deep
        if self.depth >= STALL and abs(st.speed) > 0.5:
            self.car.engine_dead = True  # water in the air intake
        if self.depth > 0.02 and abs(st.speed) > WADE_SPEED * 1.2:
            cost += WATER_SPEED_COST * (abs(st.speed) - WADE_SPEED)
            tr._flag("water_speed", t, cooldown=2.0)
        # Blocking: stopped although nothing ahead is in the way, either in the flood (the lane
        # others need: no car and no closure within 12 m) or where the traffic model would
        # already drive on. Waiting for a red light, a closure or a gap to merge is not blocking.
        in_flood = bool(flood) and v.on == LANE and (self.depth > 0.02 or flood.depth_ahead(v.elem, v.s, 20.0) > 0.02)
        clear = in_flood and self._leader_gap() > 12.0 and sim.static_block_ahead(v.elem, v.s) > 12.0
        stopped = abs(st.speed) < 0.3 and not tr.ctrl.arrived
        if stopped and (clear or v.a > 0.5):
            self.block_time += self.dt
            if self.block_time >= BLOCK_GRACE:
                self.blocking_s += self.dt
                tr._flag("blocking", t, cooldown=5.0)
            if v.on == LANE:  # the delay this costs the cars queued behind
                queued = sum(1 for o in sim.lane_veh[v.elem] if o is not v and 0 < v.s - o.s < 60.0 and o.v < 0.5)
                self.induced_delay += queued * self.dt
        else:
            self.block_time = 0.0
        return cost

    def _leader_gap(self) -> float:
        v, sim = self.tracker.veh, self.sim
        lst = sim.lane_veh[v.elem] if v.on == LANE else sim.conn_veh[v.elem]
        return min((o.s - o.length - v.s for o in lst if o is not v and o.s > v.s), default=math.inf)

    # ------------------------------------------------------------------ observation
    def render_cameras(self, names=None, size: tuple[int, int] | None = None) -> dict[str, np.ndarray]:
        names = names or self.cameras
        r = self.renderer
        if size is not None and size != self.image_size:
            r = mujoco.Renderer(self.model, size[1], size[0], max_geom=60000)
            r.scene.flags[:] = self.renderer.scene.flags
        out = {}
        for n in names:
            r.update_scene(self.data, camera=f"ego_{n}")
            out[n] = r.render().copy()
        return out

    def _observe(self) -> dict:
        st = self.car.state(self.dt)
        imgs = self.render_cameras()
        state = np.zeros(12, np.float32)
        state[0] = st.speed / 15.0
        state[1] = st.rpm / 6000.0
        state[2 + GEARS.index(st.gear)] = 1.0
        state[9] = st.steer / 0.6
        state[10] = math.sin(st.pitch)
        state[11] = float(st.shifting)
        cmd, dist = self.tracker.command()
        command = np.zeros(CMD_DIM, np.float32)
        command[COMMANDS.index(cmd)] = 1.0
        command[N_CMD - 1] = min(dist / 100.0, 1.0)
        command[N_CMD:] = self.route_preview(st)
        return {"images": np.stack([imgs[n] for n in self.cameras]), "state": state, "command": command,
                "lanes": self.lanes_beside(), "guided": self.guided()}

    def guided(self) -> np.ndarray:
        """(1,): 1 where the route preview runs in the next lane over (``EgoTracker.guided_lane``: the car
        is not in a lane that reaches the planned next street), as a navigation system's lane guidance."""
        v = self.tracker.veh
        if v is None or v.removed or v.on != LANE:
            return np.zeros(1, np.float32)
        return np.array([float(self.tracker.guided_lane() != v.elem)], np.float32)

    def lanes_beside(self) -> np.ndarray:
        """(left, right): 1 where the street has a lane in the car's direction beside the one the route
        preview runs in (``EgoTracker.guided_lane``: the car's, or the next one over toward the lane the
        planned turn needs; the lane decision is relative to it), as a lane-level navigation map has it;
        0 on single-lane streets, parking lanes, junctions."""
        out = np.zeros(2, np.float32)
        v, net = self.tracker.veh, self.sim.net
        if v is None or v.removed or v.on != LANE:
            return out
        lane = net.lanes[self.tracker.guided_lane()]
        if lane.index >= 0:
            out[0] = float(lane.index + 1 < len(net.dedges[lane.dedge].drive))
            out[1] = float(lane.index > 0)
        return out

    def route_preview(self, st=None) -> np.ndarray:
        """The planned path ahead in the car's frame: (forward, left) / ROUTE_SCALE of the points
        ``ROUTE_AHEAD`` metres along it from the point nearest the front bumper, flattened (zeros when
        the car is on no lane). Past the end of the known path it continues straight. It moves over
        to the lane the planned turn needs (``EgoTracker.guided_path``; recordings before commit
        "Route preview with lane guidance" stay in the current lane)."""
        v = self.tracker.veh
        if v is None or v.removed or v.state != "drive":
            return np.zeros(2 * len(ROUTE_AHEAD), np.float32)
        return self.path_preview(self.tracker.guided_path(60.0), st)

    def path_preview(self, path, st=None) -> np.ndarray:
        """Any path (N, 2) as ``route_preview`` gives the planned one."""
        out = np.zeros(2 * len(ROUTE_AHEAD), np.float32)
        if path is None or len(path) < 2:
            return out
        st = st if st is not None else self.car.state(self.dt)
        pl = Polyline(path)
        c, s_ = math.cos(st.yaw), math.sin(st.yaw)
        half = self.tracker.length / 2
        s0, _ = pl.project((st.x + c * half, st.y + s_ * half))
        for i, d in enumerate(ROUTE_AHEAD):
            px, py = pl.point_at(s0 + d)
            extra = s0 + d - pl.length
            if extra > 0:
                h = pl.end_heading
                px, py = px + math.cos(h) * extra, py + math.sin(h) * extra
            dx, dy = px - st.x, py - st.y
            out[2 * i] = (c * dx + s_ * dy) / ROUTE_SCALE
            out[2 * i + 1] = (-s_ * dx + c * dy) / ROUTE_SCALE
        return out

    def _info(self, expert) -> dict:
        st = self.car.state(self.dt)
        return {"privileged": {"expert": expert, "infractions": list(self.tracker.inf.events),
                               "remaining_m": self._prev_remaining if hasattr(self, "_prev_remaining") else None,
                               "pose": (st.x, st.y, st.yaw), "speed": st.speed, "weather": getattr(self, "weather", None),
                               "time": self.sim.time, "scenario": getattr(self, "scenario", None),
                               "water_depth": getattr(self, "depth", 0.0), "blocking_s": getattr(self, "blocking_s", 0.0),
                               "induced_delay_s": getattr(self, "induced_delay", 0.0)}}  # fmt: skip

    def close(self) -> None:
        self.renderer.close()
