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
    turns, firsts = [], []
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
        obs, r, term, trunc, info = env.step(env.expert_action())
        if term or trunc:
            break
    kinds = [e["kind"] for e in info["privileged"]["infractions"]]
    assert "collision" not in kinds
    assert env._prev_remaining < start  # it made progress along the route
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
