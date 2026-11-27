"""Closed-loop evaluation: each driver drives the same held-out routes; report driving metrics.

    python -m metatraffic3d.driving.evaluate --drivers expert runs/bc/policy.pt --seeds 6 --episodes 8
    python -m metatraffic3d.driving.evaluate --drivers expert --scenario flood --seeds 6 2 --episodes 5

Metrics per driver (mean over episodes): arrival rate, route completion, distance, average
speed, collisions, red-light and stop-sign violations, off-road and wrong-way events, and
infractions per km. Same seeds and weather for every driver.

``--scenario flood``: every episode is rainy with a flooded street on the route (standing
water, deep lanes, manhole fountains). Extra metrics: fountains hit, deep-water entries,
wading-speed violations, blocking events, seconds spent blocking, drowned engines, and the
delay the car caused to the cars queued behind it while stopped.
``--scenario rain``: every episode is rainy (wet grip, rain on the camera) without forcing a
flood onto the route, to tell what the rain costs a driver from what the water costs.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from ..assets import AssetLibrary
from ..config import SimConfig
from ..world import build_world
from .env import DrivingEnv

KINDS = ("collision", "red_light", "stop_sign", "off_road", "wrong_way", "speeding", "route_deviation",
         "geyser", "deep_water", "water_speed", "blocking")  # fmt: skip


def run_episode(env: DrivingEnv, driver, seed: int, max_steps: int = 2400, options: dict | None = None) -> dict:
    obs, info = env.reset(seed=seed, options=options)
    if hasattr(driver, "reset"):
        driver.reset()
    start = env._prev_remaining
    dist = 0.0
    last = None
    reason = None
    for _ in range(max_steps):
        act = env.expert_action() if driver == "expert" else driver(obs)
        obs, r, term, trunc, info = env.step(act)
        st = env.car.state()
        if last is not None:
            dist += float(np.hypot(st.x - last[0], st.y - last[1]))
        last = (st.x, st.y)
        if term or trunc:
            reason = info["reason"]
            break
    inf = info["privileged"]["infractions"]
    done = max(0.0, min(1.0, 1.0 - env._prev_remaining / max(start, 1.0)))
    out = {"arrived": float(reason == "arrived"), "completion": done if reason != "arrived" else 1.0,
           "km": dist / 1000.0, "speed_kmh": dist / max(env.sim.time - env.t0, 1e-6) * 3.6, "reason": reason,
           "weather": env.weather, "scenario": env.scenario, "flooded": float(reason == "flooded"),
           "blocking_s": env.blocking_s, "induced_delay_s": env.induced_delay}  # fmt: skip
    for k in KINDS:
        out[k] = sum(1 for e in inf if e["kind"] == k)
    return out


def summarize(rows: list[dict]) -> dict:
    km = sum(r["km"] for r in rows)
    s = {k: float(np.mean([r[k] for r in rows]))
         for k in ("arrived", "completion", "km", "speed_kmh", "flooded", "blocking_s", "induced_delay_s")}  # fmt: skip
    for k in KINDS:
        s[k + "_per_km"] = sum(r[k] for r in rows) / max(km, 1e-6)
    s["episodes"] = len(rows)
    s["reasons"] = {x: sum(1 for r in rows if r["reason"] == x) for x in {r["reason"] for r in rows}}
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drivers", nargs="+", default=["expert"], help="'expert' or checkpoint paths")
    ap.add_argument("--seeds", type=int, nargs="+", default=[6])
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--route", type=float, nargs=2, default=[300.0, 800.0], help="route length range (m)")
    ap.add_argument("--out", default="runs/eval.json")
    ap.add_argument("--two-pedals", action="store_true", help="use raw throttle and brake (no one-pedal rule)")
    ap.add_argument("--turn-cap", type=float, default=0.0,
                    help="speed-mode policies: cap the target speed at this many m/s within 25 m of a turn (0 = off)")
    ap.add_argument("--hold", type=float, default=None,
                    help="speed-mode policies: cruise control's hold band in m/s (default: the checkpoint's)")
    ap.add_argument("--stop-sign-wait", type=float, default=None,
                    help="policies with the stop output: seconds standing at a stop sign before moving off "
                         "(default control.STOP_SIGN_WAIT, 0 = off)")  # fmt: skip
    ap.add_argument("--unfreeze-wait", type=float, default=None,
                    help="policies with the stop output: seconds standing still mid-block with no light or sign "
                         "ahead before creeping on (default control.UNFREEZE_WAIT, 0 = off)")  # fmt: skip
    ap.add_argument("--lane-move", type=float, default=None,
                    help="policies with the lane decision: move over a lane when P(left) + P(right) reaches this "
                         "(default: the likeliest lane at transformer.LANE_CONF)")  # fmt: skip
    ap.add_argument("--no-lane-map", action="store_true",
                    help="policies with the lane decision: may move to a side where the map has no lane")
    ap.add_argument("--guide-look", action="store_true",
                    help="policies with route steering: where the route preview runs in the next lane over (a move "
                         "the route needs, obs['guided']), steer with the autopilot's lane-change look-ahead "
                         "(transformer.guided_look)")  # fmt: skip
    ap.add_argument("--junction-wait", type=float, default=0.0,
                    help="policies with the stop output: seconds standing near a junction with the light reader sure of "
                         "a green light or none before creeping on (0 = off; control.JUNCTION_WAIT is 20)")  # fmt: skip
    ap.add_argument("--creep", action="store_true",
                    help="policies with the stop output: mid-block, inching on below control.CREEP m/s counts as "
                         "standing still towards control.UNFREEZE_WAIT")  # fmt: skip
    ap.add_argument("--map-side", type=float, default=None,
                    help="policies with the lane decision and --lane-move: after this many seconds without a move, a "
                         "wish for a side without a lane counts towards a move to the other side "
                         "(transformer.MAP_SIDE_REST is 5)")  # fmt: skip
    ap.add_argument("--no-road-rules", action="store_true",
                    help="policies with the stop output: no hand-written stop-sign and arrival stops (control.FullStop, "
                         "control.StopSign)")  # fmt: skip
    ap.add_argument("--scenario", choices=["standard", "rain", "flood"], default="standard",
                    help="rain: every episode rainy; flood: rain and a flooded street with manhole fountains on "
                         "every route")  # fmt: skip
    a = ap.parse_args(argv)
    options = {"standard": None, "rain": {"weather": "rain", "flood": False}, "flood": {"flood": True}}[a.scenario]
    from .policy import load_policy

    kw = dict(one_pedal=not a.two_pedals, turn_cap=a.turn_cap, hold=a.hold, stop_sign_wait=a.stop_sign_wait,
              road_rules=not a.no_road_rules, unfreeze_wait=a.unfreeze_wait, lane_move=a.lane_move,
              lane_map=not a.no_lane_map, guide_look=a.guide_look, junction_wait=a.junction_wait,
              creep=a.creep, map_side=a.map_side)
    drivers = {d: ("expert" if d == "expert" else load_policy(d, **kw)) for d in a.drivers}
    results: dict[str, list] = {d: [] for d in drivers}
    for map_seed in a.seeds:
        cfg = SimConfig()
        cfg.map.seed = map_seed
        assets = AssetLibrary("auto")
        world = build_world(cfg, assets=assets)
        env = DrivingEnv(cfg, world, assets=assets, seed=map_seed, route_m=tuple(a.route),
                         max_seconds=a.max_steps * 0.1)  # fmt: skip
        for ep in range(a.episodes):
            seed = 900_000 + map_seed * 100 + ep
            for name, drv in drivers.items():
                t0 = time.time()
                row = run_episode(env, drv, seed, a.max_steps, options)
                row.update(map=map_seed, ep=ep)
                results[name].append(row)
                label = os.path.basename(os.path.dirname(name)) if name.endswith(".pt") else name
                print(f"{label} map {map_seed} ep {ep}: {row['reason']} completion {row['completion']:.2f} "
                      f"{row['km']:.2f} km collisions {row['collision']} red {row['red_light']} "
                      f"fountains {row['geyser']} deep {row['deep_water']} blocking {row['blocking_s']:.0f}s "
                      f"[{time.time() - t0:.0f}s]", flush=True)  # fmt: skip
    summary = {name: summarize(rows) for name, rows in results.items()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"summary": summary, "episodes": results}, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
