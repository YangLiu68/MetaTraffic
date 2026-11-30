import numpy as np
import pytest

from metatraffic3d.marl.baselines import POLICIES
from metatraffic3d.marl.taxi_env import TaxiEnv

from .conftest import small_cfg


def test_taxi_env_runs_and_is_deterministic(small_world):
    cfg = small_cfg()
    cfg.taxi.episode_seconds = 300
    cfg.taxi.num_taxis = 3
    out = []
    for _ in range(2):
        env = TaxiEnv(cfg, small_world)
        obs, _ = env.reset(seed=5)
        assert set(obs) == set(env.possible_agents)
        while env.agents:
            acts = {a: POLICIES["greedy_feasible"](o) for a, o in obs.items()}
            for a, o in obs.items():
                assert o["mask"][acts[a]] == 1
            obs, rew, term, trunc, info = env.step(acts)
        out.append(info[env.possible_agents[0]]["episode"])
    assert out[0] == out[1]


@pytest.mark.slow
def test_driving_env_expert_drives(small_world, tmp_path):
    pytest.importorskip("mujoco")
    from metatraffic3d.assets import AssetLibrary
    from metatraffic3d.driving.env import DrivingEnv

    env = DrivingEnv(small_cfg(), small_world, image_size=(96, 64), weather="clear", route_m=(150, 500),
                     out_dir=str(tmp_path), assets=AssetLibrary("procedural"), seed=2)
    obs, info = env.reset(seed=3, options={"warmup": 2})
    assert obs["images"].shape == (4, 64, 96, 3) and obs["images"].dtype == np.uint8
    start = env._prev_remaining
    from metatraffic3d.driving.env import CMD_DIM, COMMANDS, N_CMD, ROUTE_AHEAD, ROUTE_SCALE

    assert obs["command"].shape == (CMD_DIM,)
    assert set(obs) == set(env.observation_space.spaces)
    turns, firsts, commands, routes, beside = [], [], [], [], []
    for _ in range(300):
        code, dist = env.control_ahead()  # what the next junction asks for: a perception label
        assert 0 <= code < 5 and 0.0 <= dist <= 40.0
        # route preview: the planned path ahead in the car's frame, a step at a time along it
        pts = obs["command"][N_CMD:].reshape(-1, 2) * ROUTE_SCALE
        firsts.append(pts[0])  # 2 m past the front bumper: ~4.5 m ahead of the centre, except in tight turns
        gaps = np.hypot(*np.diff(pts, axis=0).T)  # chords of the path: no longer than the arcs between them
        assert np.all(gaps <= np.diff(ROUTE_AHEAD) + 0.01)
        cmd = COMMANDS[int(obs["command"][: len(COMMANDS)].argmax())]
        if cmd in ("left", "right") and obs["command"][N_CMD - 1] * 100 < 8.0:
            turns.append((cmd, pts[-1, 1]))
        label = env.expert_action()
        assert label["route"].shape == (2 * len(ROUTE_AHEAD),)  # the path it steers by, as the preview
        commands.append(obs["command"])
        beside.append(obs["lanes"])  # the map's lanes beside the car's: (left, right)
        assert obs["guided"].shape == (1,) and float(obs["guided"][0]) in (0.0, 1.0)  # the preview one lane over
        routes.append(label["route"])
        obs, r, term, trunc, info = env.step(label)
        if term or trunc:
            break
    kinds = [e["kind"] for e in info["privileged"]["infractions"]]
    assert "collision" not in kinds
    assert env._prev_remaining < start  # it made progress along the route
    from metatraffic3d.driving.transformer import lane_label

    lane = lane_label(np.array(commands), np.array(routes))  # no water, no fountains: it keeps the preview's lane
    assert (lane >= 0).sum() > 50 and (lane > 0).sum() <= 0.1 * (lane >= 0).sum()
    beside = np.array(beside)
    assert set(np.unique(beside)) <= {0.0, 1.0} and all(beside[lane == k, k - 1].all() for k in (1, 2))
    net = env.sim.net
    for ln in net.lanes:  # drive lane index + 1 is the one to the left (lanes_beside)
        drive = net.dedges[ln.dedge].drive
        if ln.kind == "drive" and ln.index + 1 < len(drive):
            x, y, h = ln.path.pose_at(ln.length / 2)
            ox, oy = net.lanes[drive[ln.index + 1]].path.point_at(net.lanes[drive[ln.index + 1]].length / 2)
            assert np.cos(h) * (oy - y) - np.sin(h) * (ox - x) > 1.0
    assert all((y > 3.0) if cmd == "left" else (y < -3.0) for cmd, y in turns)  # the preview bends with the turn
    ahead, side = np.median(firsts, axis=0)
    assert 3.5 < ahead < 5.5 and abs(side) < 0.5
    assert 0.0 <= env.expert_action()["speed"] < 20.0  # the target speed behind its pedals is a label


@pytest.mark.slow
def test_the_autopilots_target_speed_drives_through_cruise_control(small_world, tmp_path):
    """What a target-speed agent does at run time, given a perfect target: steering and target
    speed from the autopilot, pedals and gear from cruise control reading only the observed
    state. It gets as far as the autopilot itself, without a collision."""
    pytest.importorskip("mujoco")
    from metatraffic3d.assets import AssetLibrary
    from metatraffic3d.driving.control import SpeedDriver
    from metatraffic3d.driving.env import DrivingEnv

    env = DrivingEnv(small_cfg(), small_world, image_size=(96, 64), weather="clear", route_m=(150, 500),
                     out_dir=str(tmp_path), assets=AssetLibrary("procedural"), seed=2)
    progress = {}
    for cruise in (False, True):
        obs, info = env.reset(seed=3, options={"warmup": 2})
        start, drv = env._prev_remaining, SpeedDriver(env.dt)
        for _ in range(300):
            act = env.expert_action()
            if cruise:
                throttle, brake, gear = drv(act["speed"], obs["state"])
                act = {"control": np.array([act["control"][0], throttle, brake], np.float32), "gear": gear}
            obs, r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        assert "collision" not in [e["kind"] for e in info["privileged"]["infractions"]]
        progress[cruise] = start - env._prev_remaining
    assert progress[True] > 0.9 * progress[False] > 20.0


def test_route_preview_moves_over_to_the_lane_the_turn_needs(small_world):
    """Lane guidance: in a lane that cannot make the planned turn, the guided path moves one lane
    over and goes on through that turn; in a lane that can, it is the plain path ahead. ``guided_lane``
    (what the map's lanes beside are relative to) is the lane it runs in."""
    from types import SimpleNamespace

    from metatraffic3d.driving.ego import EgoTracker
    from metatraffic3d.traffic.sim import LANE

    net = small_world.net
    cases = 0
    for de in (net.dedges.values() if isinstance(net.dedges, dict) else net.dedges):
        lanes = [net.lanes[li] for li in de.drive]
        for lane in lanes:
            for nxt_de in {d for other in lanes for d in other.out_conns} - set(lane.out_conns):
                v = SimpleNamespace(on=LANE, conn=None, next_de=nxt_de, elem=lane.id, s=0.3 * lane.length)
                me = SimpleNamespace(veh=v, net=net, path_ahead=lambda length: None)
                me.guided_lane = lambda me=me: EgoTracker.guided_lane(me)
                path = EgoTracker.guided_path(me, 60.0)
                one_over = net.lanes[de.drive[lane.index + (1 if any(
                    nxt_de in o.out_conns and o.index > lane.index for o in lanes) else -1)]]
                assert me.guided_lane() == one_over.id
                assert np.hypot(*(path[0] - one_over.path.point_at(0.3 * one_over.length - 5.0))) < 1.0
                assert np.hypot(*(path[0] - lane.path.point_at(0.3 * lane.length - 5.0))) > 2.0
                if nxt_de in one_over.out_conns:  # and it goes on along the turn onto the planned street
                    end = net.lanes[net.connectors[one_over.out_conns[nxt_de][0]].to_lane]
                    assert end.dedge == nxt_de and np.hypot(*(path[-1] - end.path.point_at(min(60.0, end.length)))) < 1.0
                cases += 1
            for nxt_de in lane.out_conns:
                v = SimpleNamespace(on=LANE, conn=None, next_de=nxt_de, elem=lane.id, s=0.3 * lane.length)
                me = SimpleNamespace(veh=v, net=net, path_ahead=lambda length: "plain")
                me.guided_lane = lambda me=me: EgoTracker.guided_lane(me)
                assert EgoTracker.guided_path(me) == "plain" and me.guided_lane() == lane.id
    assert cases > 0


def test_an_entry_without_a_grant_keeps_the_planned_turn(small_world):
    """Run through a stop line on the planned turn, the ego is matched to that turn path, not to
    whichever starts out nearest (they all start at the line); with no plan, the best fit."""
    import functools
    from types import SimpleNamespace

    from metatraffic3d.driving.ego import EgoTracker

    net = small_world.net
    kept = n = 0
    for lane in net.lanes:
        cids = [c for cs in getattr(lane, "out_conns", {}).values() for c in cs]
        if len(cids) < 2:
            continue
        node = net.connectors[cids[0]].node
        for plan in cids:
            path = net.connectors[plan].path
            (fx, fy), yaw = path.point_at(1.0), path.heading_at(1.0)  # just past the line, on the planned turn
            v = SimpleNamespace(conn=plan, next_de=None)
            me = SimpleNamespace(veh=v, net=net)
            me._best_connector = functools.partial(EgoTracker._best_connector, me)
            got = EgoTracker._entry_connector(me, node, lane, fx, fy, yaw)
            kept += got == plan
            n += 1
            v.conn = None
            assert EgoTracker._entry_connector(me, node, lane, fx, fy, yaw) == me._best_connector(
                node, lane.id, fx + np.cos(yaw) * 4.0, fy + np.sin(yaw) * 4.0)
    assert n > 100 and kept > 0.99 * n  # (best fit 4 m on, as before: 69%)
