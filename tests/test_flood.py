import math

import numpy as np
import pytest

from metatraffic3d.traffic.demand import demand_weights
from metatraffic3d.traffic.events import IncidentManager
from metatraffic3d.traffic.flood import DEEP, GEYSER_RADIUS, WADE_SPEED, FloodMap, Puddle, box_distance
from metatraffic3d.traffic.sim import TrafficSim

from .conftest import small_cfg


def _sim(world, seed=1, weather="rain"):
    sim = TrafficSim(world.net, small_cfg(), demand_weights(world), seed=seed)
    sim.height = world.terrain.height
    sim.set_weather(weather)
    return sim


def _floods(sim, seeds=range(12)):
    out = []
    for seed in seeds:
        inc = IncidentManager(sim, seed=seed, rates={}, initial_construction=0)
        z = inc._start("flood")
        if z is not None:
            out.append((inc, z))
    if not out:
        pytest.skip("no street in the small test city can flood")
    return out


def test_flood_leaves_a_clear_lane_and_closes_the_hazards(small_world):
    sim = _sim(small_world)
    net = sim.net
    for inc, z in _floods(sim):
        de = net.lanes[z.geysers[0].lane if z.geysers else z.puddles[0].lane].dedge
        lanes = list(net.dedges[de].drive)
        depth = {p.lane: p.depth for p in z.puddles}
        assert all(lane_id in depth for lane_id in lanes)  # the whole street is under water
        clear = [lane_id for lane_id in lanes if depth[lane_id] < DEEP and not sim.flood.geysers_on(lane_id)]
        assert clear  # one lane can always be driven
        for g in z.geysers:  # every fountain is inside a closed span of its lane, and a low boil
            assert 0.3 <= g.height <= 1.2
            assert any(a <= g.s - GEYSER_RADIUS and g.s + GEYSER_RADIUS <= b for a, b in sim.static_blocks[g.lane])
        for p in z.puddles:  # deep water is closed over its whole length
            if p.depth >= DEEP:
                assert any(a <= p.s0 and p.s1 <= b for a, b in sim.static_blocks[p.lane])
        inc._finish(z)
        assert not sim.flood
        assert all(span not in sim.static_blocks.get(lane_id, []) for lane_id, span in z.lanes)


def test_streets_flood_only_in_rain(small_world):
    sim = _sim(small_world, weather="clear")
    sim.incidents = IncidentManager(sim, seed=2, rates={}, initial_construction=0)
    for _ in range(300):
        sim.step(1.0)
    assert not sim.flood
    sim.set_weather("rain")
    sim.incidents.reset(seed=2)
    assert sim.flood or not any(sim.incidents.floodable(d) for d in small_world.net.dedges.values())


def test_flood_stream_leaves_other_incidents_unchanged(small_world):
    logs = []
    for floods in (True, False):
        sim = _sim(small_world, seed=4, weather="clear")
        sim.incidents = IncidentManager(sim, seed=4, floods=floods)
        for _ in range(400):
            sim.step(1.0)
        logs.append(sim.incidents.log)
    assert logs[0] == logs[1]  # dry episodes replay exactly as before floods existed


def test_traffic_wades_slowly_and_never_drives_over_a_fountain(small_world):
    sim = _sim(small_world, seed=3)
    sim.incidents = IncidentManager(sim, seed=3, initial_construction=0)
    if not sim.flood.geysers:
        pytest.skip("no flood in the small test city")
    for _ in range(600):
        sim.step(1.0)
        for lane_id, lst in enumerate(sim.lane_veh):
            for a, b in zip(lst, lst[1:]):
                assert a.s - a.length - b.s > -0.05
            for v in lst:
                if v.state != "drive" or v.external:
                    continue
                if sim.flood.depth(lane_id, v.s - v.length / 2) > 0:
                    assert v.v <= WADE_SPEED + 0.3  # every vehicle type: an ambulance wades too
                for g in sim.flood.geysers_on(lane_id):
                    assert not (v.s - v.length - GEYSER_RADIUS < g.s < v.s + GEYSER_RADIUS)
    assert sim.stats.arrived > 0 and sim.stats.teleported <= 3


def test_water_ahead_brakes_smoothly():
    fm = FloodMap()
    fm.add([Puddle(lane=0, s0=100.0, s1=140.0, depth=0.1)], [])
    limits = [fm.limit(0, s) for s in (0.0, 50.0, 90.0, 100.0, 120.0)]
    assert limits == sorted(limits, reverse=True)
    assert limits[-1] == pytest.approx(WADE_SPEED) and limits[-2] == pytest.approx(WADE_SPEED)
    assert fm.limit(0, 150.0) == math.inf and fm.limit(1, 120.0) == math.inf
    assert fm.limit(0, 144.0, length=4.6) == pytest.approx(WADE_SPEED)  # until the rear is out of the water
    assert fm.depth(0, 120.0) == 0.1 and fm.depth(0, 99.0) == 0.0
    assert fm.depth_ahead(0, 50.0, 60.0) == 0.1 and fm.depth_ahead(0, 50.0, 40.0) == 0.0


def test_fountain_follows_its_pressure_head():
    from metatraffic3d.traffic.flood import G, Geyser

    g = Geyser(0.0, 0.0, 0, 0.0, height=1.5, phase=0.7, period=3.2)
    heights = np.array([g.jet(t) for t in np.arange(0.0, 60.0, 0.1)])
    assert heights.min() > 0.3 * g.height and heights.max() < 1.6 * g.height  # breathes, surges, never stops
    assert g.jet(12.3) == g.jet(12.3)  # a pure function of time: replays draw the same water
    assert g.exit_speed(5.0) == pytest.approx(math.sqrt(2 * G * g.jet(5.0)))
    assert 2000.0 < g.thrust(5.0) < 12000.0
    blobs = np.concatenate([g.spray(t) for t in np.arange(0.0, 20.0, 0.1)])
    seen = blobs[blobs[:, 4] > 0]
    assert len(seen) > 0.5 * len(blobs)
    assert seen[:, 2].max() <= heights.max() + 0.05  # ballistic: no blob rises above the jet
    assert np.hypot(seen[:, 0], seen[:, 1]).max() < 3.0  # and they fall back near the manhole
    assert np.allclose(g.spray(7.0), g.spray(7.0))
    foam = np.concatenate([g.churn(t) for t in np.arange(0.0, 20.0, 0.1)])
    assert np.allclose(g.churn(7.0), g.churn(7.0))
    r = np.hypot(foam[:, 0], foam[:, 1])
    assert r.max() < 3.5 * g.foam_radius and np.abs(foam[:, 4]).max() < 0.1 * g.height  # carried off, bobbing at the surface
    assert foam[:, 0].mean() > 0.3  # the current takes the foam downstream (+x)
    assert ((foam[:, 5] >= 0) & (foam[:, 5] <= 1)).all()


def test_box_distance():
    assert box_distance(0.0, 0.0, 0.0, 0.0, 0.3, 4.6, 1.85) < 0  # inside the car
    assert box_distance(4.3, 0.0, 0.0, 0.0, 0.0, 4.6, 1.85) == pytest.approx(2.0)
    assert box_distance(0.0, 3.0, 0.0, 0.0, 0.0, 4.6, 1.85) == pytest.approx(3.0 - 0.925)
    assert box_distance(0.0, 4.3, 0.0, 0.0, math.pi / 2, 4.6, 1.85) == pytest.approx(2.0)


def test_autopilot_heads_for_the_clear_lane(small_world):
    pytest.importorskip("mujoco")
    from metatraffic3d.driving.ego import EgoTracker
    from metatraffic3d.driving.expert import SEE, ExpertDriver

    sim = _sim(small_world, seed=5)
    net = sim.net
    for inc, z in _floods(sim, range(20)):
        de = net.dedges[net.lanes[z.puddles[0].lane].dedge]
        s0 = max(min(p.s0 for p in z.puddles) - 10.0, 6.0)
        # lanes closed (deep water, a fountain) within what the cameras can make out from s0
        bad = {li for li in de.drive if sim.static_block_ahead(li, s0) < SEE or sim.flood.depth_ahead(li, s0, SEE) >= DEEP}
        start = next((lane_id for lane_id in de.drive if lane_id in bad), None)
        if start is None or len(bad) == len(de.drive):
            inc._finish(z)
            continue
        tr = EgoTracker(sim)
        tr.spawn(start, s0, (de.id ^ 1, 10.0))
        ex = ExpertDriver(tr)
        v = tr.veh
        costs = {li: ex._lane_cost(v, net.lanes[start], li) for li in de.drive}
        best = min(costs, key=costs.get)
        assert best not in bad and costs[best] < costs[start]
        ex._target_path()
        if ex.lc_lane is not None:  # moving one lane toward the clear one (if the gap allows)
            k, kb = net.lanes[start].index, net.lanes[best].index
            assert net.lanes[ex.lc_lane].index == k + int(np.sign(kb - k))
        return
    pytest.skip("no flood with a closed lane in the small test city")


def test_autopilot_reacts_to_what_the_cameras_can_see(small_world):
    # the teacher may only act on a fountain the camera-only student can make out: one well
    # beyond SEE leaves the lane open, the same fountain within SEE closes it
    pytest.importorskip("mujoco")
    from metatraffic3d.driving.ego import EgoTracker
    from metatraffic3d.driving.expert import SEE, ExpertDriver
    from metatraffic3d.traffic.flood import Geyser

    sim = _sim(small_world, seed=5)
    net = sim.net
    de = max((d for d in net.dedges.values() if len(d.drive) >= 2), key=lambda d: min(net.lanes[i].length for i in d.drive))
    lanes = [net.lanes[i] for i in de.drive]
    if min(lane.length for lane in lanes) < SEE + 40.0:
        pytest.skip("no long multi-lane street in the small test city")
    closure0 = SEE + 25.0
    shallow, fountain = lanes[0], lanes[1]  # the fountain lane is the one the car is in
    x, y, _ = fountain.path.pose_at(closure0 + 7.0)
    sim.flood.add([], [Geyser(x, y, fountain.id, closure0 + 7.0, 0.6)])
    sim.static_blocks.setdefault(fountain.id, []).append((closure0, closure0 + 14.0))
    tr = EgoTracker(sim)
    tr.spawn(fountain.id, 0.5, (de.id ^ 1, 10.0))
    ex = ExpertDriver(tr)
    assert ex._lane_cost(tr.veh, fountain, fountain.id) < 100.0  # 55 m away: not visible yet
    tr.veh.s = closure0 - SEE + 10.0
    assert ex._lane_cost(tr.veh, fountain, fountain.id) >= 100.0  # 20 m away: go round it
    assert ex._lane_cost(tr.veh, fountain, shallow.id) < 100.0


def test_autopilot_changes_lanes_gently_from_a_standstill(small_world):
    # a flood episode can start in the fountain lane: the autopilot pulls away toward the
    # shallow lane with a gentle steer, not at full lock (an agent copying it would turn off the road)
    pytest.importorskip("mujoco")
    from metatraffic3d.backends.mujoco.vehicle import EgoState
    from metatraffic3d.driving.ego import EgoTracker
    from metatraffic3d.driving.expert import ExpertDriver

    sim = _sim(small_world, seed=5)
    net = sim.net
    de = max((d for d in net.dedges.values() if len(d.drive) >= 2), key=lambda d: min(net.lanes[i].length for i in d.drive))
    shallow, fountain = (net.lanes[i] for i in de.drive[:2])
    sim.static_blocks.setdefault(fountain.id, []).append((30.0, 44.0))  # a fountain 15 m ahead
    tr = EgoTracker(sim)
    tr.spawn(fountain.id, 15.0, (de.id ^ 1, 10.0))
    ex = ExpertDriver(tr)
    x, y, h = tr.pose_on_lane(fountain.id, 15.0)
    st = EgoState(0.0, 800.0, "1", 0.0, False, x, y, 0.0, h, 0.0, 0.0, 0.0, 0.0)
    steer = ex.act(st)[0]
    assert ex.lc_lane == shallow.id  # it does move over
    assert 0.05 < abs(steer) < 0.35


@pytest.mark.slow
def test_driving_env_flood_scenario(small_world, tmp_path):
    pytest.importorskip("mujoco")
    from metatraffic3d.assets import AssetLibrary
    from metatraffic3d.driving.env import DrivingEnv

    env = DrivingEnv(small_cfg(), small_world, image_size=(96, 64), route_m=(150, 500), out_dir=str(tmp_path),
                     assets=AssetLibrary("procedural"), seed=2, max_seconds=90)  # fmt: skip
    obs, info = env.reset(seed=3, options={"flood": True, "warmup": 5})
    if env.scenario != "flood":
        pytest.skip("no street in the small test city can flood")
    assert env.weather == "rain" and env.sim.flood.geysers
    wet = waked = 0
    for _ in range(900):
        obs, r, term, trunc, info = env.step(env.expert_action())
        wet += env.depth > 0
        waked += env.city._wakes_shown > 0
        if term or trunc:
            break
    kinds = [e["kind"] for e in info["privileged"]["infractions"]]
    assert wet > 0  # it drove through the water
    assert waked > 0  # pushing a bow wave
    assert not {"collision", "geyser", "deep_water", "blocking"} & set(kinds)
    assert info["reason"] != "flooded"


def test_water_texture_tiles_seamlessly():
    from metatraffic3d.backends.mujoco.scene import water_texture

    img = water_texture(128).astype(float).mean(-1)
    inner_u = np.abs(np.diff(img, axis=1)).mean()
    inner_v = np.abs(np.diff(img, axis=0)).mean()
    assert np.abs(img[:, 0] - img[:, -1]).mean() < 1.5 * inner_u  # no seam where copies meet along the lane
    assert np.abs(img[0] - img[-1]).mean() < 1.5 * inner_v  # nor across it
    assert inner_v > 1.5 * inner_u  # streaks run along the lane
