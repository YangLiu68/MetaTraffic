"""RL fine-tuning of the pre-trained DriveFormer policy (PPO, BC-regularised).

    python -m metatraffic3d.driving.rl --init runs/bc_tf/policy.pt --out runs/rl --steps 20000

The vision backbone stays frozen (each frame is encoded once); the transformer, its heads and
the action std are trained with PPO on the environment reward (route progress, comfort,
infraction penalties, collision and arrival terms). A behaviour-cloning term on the expert's
labels for the visited states (``--bc-coef``) keeps the policy from forgetting how to drive
while RL improves it (as in DAPG / BC-regularised PPO). Episodes cut off by the time limit are
bootstrapped from the value of their last observation. The value head was never trained by
behaviour cloning, so the first ``--critic-warmup`` rollouts fit only the value (and BC) terms
before any policy-gradient step.

Exploration uses the action the policy takes at run time. That action keeps only the larger of
throttle and brake (``policy.pick_one_pedal``), so RL samples two numbers: the steering and one
signed pedal (+throttle / -brake) around that action. Sampling throttle and brake separately
let the noise press a pedal whose mean is zero half of the time, so random brake taps had to be
beaten with more throttle, and without the noise the policy then drove too fast. The gear is
not explored: the most likely gear is used and only the imitation term trains it.

A checkpoint that drives by target speed (``"speed"``, see ``control.py``) explores the
steering and its speed-target output instead, and the sampled target goes through the same
cruise control and gearbox as at run time, so the noise is a smooth change of the speed asked
for rather than pedal taps. Its imitation term also trains the speed target on the autopilot's
and, where recorded, the junction-control head on what the next junction asks for; models with
lamp-colour detail (``"detail"``) get it from the raw frames, as at run time.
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
from .control import SpeedDriver
from .env import DrivingEnv
from .jpeg import roundtrip
from .policy import bc_loss, device
from .transformer import (
    DT,
    HIST,
    PCA,
    STRIDE,
    SpatialEncoder,
    colour_tokens,
    history_index,
    load_weights,
    make_driveformer,  # fmt: skip
    target_output,
    target_speed,
)


def action_dist(mean, log_std):
    """Gaussian over (steer, signed pedal) centred on the run-time action: the larger pedal,
    as +throttle or -brake."""
    import torch

    thr, brk = mean[:, 1], mean[:, 2]
    loc = torch.stack([mean[:, 0], torch.where(thr >= brk, thr, -brk)], 1)
    return torch.distributions.Normal(loc, log_std[:2].exp())


def speed_dist(mean, speed_out, log_std):
    """Gaussian over (steer, speed-target output) centred on what the policy drives with."""
    import torch

    return torch.distributions.Normal(torch.stack([mean[:, 0], speed_out], 1), log_std[:2].exp())


def to_control(sample) -> np.ndarray:
    """(steer, signed pedal) -> (steer, throttle, brake), one pedal at a time."""
    steer, p = float(np.clip(sample[0], -1, 1)), float(np.clip(sample[1], -1, 1))
    return np.array([steer, max(p, 0.0), max(-p, 0.0)], np.float32)


class History:
    """Rolling per-episode buffer of encoded frames and states."""

    def __init__(self) -> None:
        self.frames: list = []
        self.states: list = []
        self.details: list = []

    def push(self, feat, state, det=None) -> tuple:
        """Add a frame; returns (img, ages, states, det or None) of the history window."""
        import torch

        self.frames.append(feat)
        self.states.append(torch.as_tensor(state))
        self.details.append(det)
        keep = HIST * STRIDE + 1
        if len(self.frames) > keep:
            self.frames, self.states, self.details = self.frames[-keep:], self.states[-keep:], self.details[-keep:]
        idx, ages = history_index(len(self.frames) - 1)
        img = torch.stack([self.frames[i] for i in idx])
        st = torch.stack([self.states[i] for i in idx])
        dt = torch.stack([self.details[i] for i in idx]) if det is not None else None
        return img, torch.as_tensor(ages, dtype=torch.float32), st, dt


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", default="runs/rl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[4, 7, 9, 11])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--rollout", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bc-coef", type=float, default=0.5)
    ap.add_argument("--speed-coef", type=float, default=2.0, help="imitation weight of the speed target (speed mode)")
    ap.add_argument("--control-coef", type=float, default=0.5, help="weight of the junction-control label")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--critic-warmup", type=int, default=2, help="rollouts that train only value + BC")
    ap.add_argument("--minibatch", type=int, default=32, help="PPO minibatch (memory: attention over ~250 tokens)")
    ap.add_argument("--init-std", type=float, default=0.1, help="starting exploration std (steer, pedal)")
    ap.add_argument("--speed-std", type=float, default=0.25,
                    help="speed mode: starting exploration std of the speed-target output (x2 m/s^2 for 'accel')")
    ap.add_argument("--flood-share", type=float, default=0.0,
                    help="share of episodes that are rainy with a flooded street (fountains, deep lanes) on the route")  # fmt: skip
    ap.add_argument("--episode-seed", type=int, default=500_000, help="seed of the first episode")
    a = ap.parse_args(argv)
    import math

    import torch

    os.makedirs(a.out, exist_ok=True)
    dev = device()
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    assert ck.get("arch") == "transformer", "RL fine-tuning expects a DriveFormer checkpoint"
    speed_mode = ck.get("target", "speed") if ck.get("speed") else None  # how the checkpoint drives (policy.py)
    detail = int(ck.get("detail", 0))
    model = make_driveformer(ck["n_cams"], feat_dim=ck.get("feat_dim", 512), detail_dim=detail,
                             blind_wheel=bool(ck.get("blind_wheel")), route_dim=int(ck.get("route", 0)),
                             route_steer=bool(ck.get("route_steer"))).to(dev)
    load_weights(model, ck["model"])
    with torch.no_grad():
        model.log_std.fill_(math.log(a.init_std))
        if speed_mode:
            model.log_std[1] = math.log(a.speed_std)
    enc = SpatialEncoder(dev)
    pca = PCA(ck["pca_mean"], ck["pca_comp"]) if "pca_comp" in ck else None
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    rng = np.random.default_rng(0)
    envs = []
    for s in a.seeds:
        cfg = SimConfig()
        cfg.map.seed = s
        assets = AssetLibrary("auto")
        envs.append(DrivingEnv(cfg, build_world(cfg, assets=assets), assets=assets, seed=s, flood_share=a.flood_share))
    env_i, ep_seed = 0, a.episode_seed
    env = envs[0]
    obs, info = env.reset(seed=ep_seed)
    hist = History()
    cruise = SpeedDriver(DT)
    ep_ret, ep_len, episodes, log = 0.0, 0, [], []
    t0 = time.time()
    total = 0

    def encode(o):
        f = enc(roundtrip(o["images"])[None])[0]  # JPEG round trip, like the recorded training frames
        det = torch.as_tensor(colour_tokens(o["images"])) if detail else None  # raw frames, as collect stores them
        return (pca(f) if pca is not None else f).half().cpu(), det

    def forward(img, ages, st, cm, det):
        """Batched model call; det is uint8 lamp colour (or None)."""
        d = det.to(dev).float() / 255.0 if det is not None else None
        return model(img.float().to(dev), ages.to(dev), st.to(dev), cm.to(dev), d)

    def dist_of(mean):
        return speed_dist(mean, model.last_speed, model.log_std) if speed_mode else action_dist(mean, model.log_std)

    def push(o):
        f, det = encode(o)
        return hist.push(f, o["state"], det)

    cur = push(obs)
    while total < a.steps:
        keys = ("img", "ages", "states", "cmd", "det", "act", "logp", "val", "rew", "done", "term", "boot",
                "e_ctl", "e_gear", "e_speed", "speed", "jct")  # fmt: skip
        buf = {k: [] for k in keys}
        model.eval()
        for _ in range(a.rollout):
            img, ages, st, det = cur
            cm = torch.as_tensor(obs["command"])
            jct = env.control_ahead()[0]  # label of the state the action is taken in
            with torch.no_grad():
                mean, gl, _, v = forward(img[None], ages[None], st[None], cm[None], det[None] if det is not None else None)
                dist = dist_of(mean)
                act = dist.sample()
                logp = dist.log_prob(act).sum(1)
                gear = int(gl[0].argmax().item())
            x = act[0].cpu().numpy()
            if speed_mode:  # the sampled target through cruise control, as TransformerRunner drives
                v_now = float(obs["state"][0]) * 15.0
                throttle, brake, gear = cruise(target_speed(float(x[1]), v_now, speed_mode), obs["state"])
                control = np.array([float(np.clip(x[0], -1, 1)), throttle, brake], np.float32)
            else:
                control = to_control(x)
            obs2, r, term, trunc, info = env.step({"control": control, "gear": gear})
            ex = info["privileged"]["expert"]
            nxt = push(obs2)
            boot = 0.0
            if trunc and not term:  # cut off by a time limit: the future still has value
                with torch.no_grad():
                    i2, a2, s2, d2 = nxt
                    _, _, _, vb = forward(i2[None], a2[None], s2[None], torch.as_tensor(obs2["command"])[None],
                                          d2[None] if d2 is not None else None)  # fmt: skip
                boot = float(vb.item())
            for k, val in (("img", img), ("ages", ages), ("states", st), ("cmd", cm), ("det", det), ("act", act[0].cpu()),
                           ("logp", logp[0].cpu()), ("val", v[0].cpu()), ("rew", r),
                           ("done", term or trunc), ("term", term), ("boot", boot), ("e_ctl", ex["control"]),
                           ("e_gear", ex["gear"]), ("e_speed", ex.get("speed", float("nan"))),
                           ("speed", float(obs["state"][0]) * 15.0), ("jct", jct)):  # fmt: skip
                buf[k].append(val)
            ep_ret += r
            ep_len += 1
            total += 1
            obs, cur = obs2, nxt
            if term or trunc:
                episodes.append({"return": ep_ret, "len": ep_len, "reason": info["reason"], "map": a.seeds[env_i],
                                 "infractions": len(info["privileged"]["infractions"]),
                                 "blocking_s": info["privileged"]["blocking_s"],
                                 "scenario": info["privileged"]["scenario"]})  # fmt: skip
                ep_ret, ep_len = 0.0, 0
                env_i = int(rng.integers(len(envs)))
                env = envs[env_i]
                ep_seed += 1
                obs, info = env.reset(seed=ep_seed)
                hist = History()
                cruise.reset()
                cur = push(obs)
        with torch.no_grad():
            i2, a2, s2, d2 = cur
            _, _, _, v_last = forward(i2[None], a2[None], s2[None], torch.as_tensor(obs["command"])[None],
                                      d2[None] if d2 is not None else None)  # fmt: skip
        vals = torch.stack(buf["val"]).numpy()
        rews = np.array(buf["rew"], np.float32)
        dones = np.array(buf["done"], np.float32)
        terms = np.array(buf["term"], np.float32)
        boots = np.array(buf["boot"], np.float32)
        adv = np.zeros_like(rews)
        last, nv = 0.0, float(v_last.item())
        for t in reversed(range(len(rews))):
            if dones[t]:  # episode ended here: bootstrap only if it was cut off, not finished
                nv, last = (0.0 if terms[t] else boots[t]), 0.0
            delta = rews[t] + a.gamma * nv - vals[t]
            last = delta + a.gamma * 0.95 * last
            adv[t] = last
            nv = vals[t]
        ret = adv + vals
        IMG = torch.stack(buf["img"])  # (R, T, N, 15, feat) float16 on CPU
        DET = torch.stack(buf["det"]) if detail else None  # (R, T, N, 15, 12) uint8 on CPU
        AG, ST = torch.stack(buf["ages"]).to(dev), torch.stack(buf["states"]).to(dev)
        CM = torch.stack(buf["cmd"]).to(dev)
        A, LP = torch.stack(buf["act"]).to(dev), torch.stack(buf["logp"]).to(dev)
        ADV = torch.as_tensor(adv, device=dev)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = torch.as_tensor(ret, device=dev)
        EC = torch.as_tensor(np.array(buf["e_ctl"]), device=dev)
        EG = torch.as_tensor(np.array(buf["e_gear"]), device=dev)
        ES = torch.as_tensor(np.array(buf["e_speed"], np.float32), device=dev)
        SP = torch.as_tensor(np.array(buf["speed"], np.float32), device=dev)
        JC = torch.as_tensor(np.array(buf["jct"], np.int64), device=dev)
        model.train()
        warm = len(log) < a.critic_warmup  # value head still untrained: no policy-gradient step yet
        stats = []
        for _ in range(4):
            perm = torch.randperm(len(rews))
            for i in range(0, len(perm), a.minibatch):
                b = perm[i:i + a.minibatch]
                mean, gl, _, v = forward(IMG[b], AG[b], ST[b], CM[b], DET[b] if DET is not None else None)
                dist = dist_of(mean)
                logp = dist.log_prob(A[b]).sum(1)
                ratio = (logp - LP[b]).exp()
                pg = -torch.min(ratio * ADV[b], ratio.clamp(0.8, 1.2) * ADV[b]).mean()
                vl = ((v - RET[b]) ** 2).mean()
                bcl, _ = bc_loss(mean, gl, EC[b], EG[b], pedal_logits=model.last_pedal_logits)
                if speed_mode:  # imitation of the autopilot's speed target and the junction-control label
                    known = torch.isfinite(ES[b])
                    if known.any():
                        lab = target_output(torch.nan_to_num(ES[b]), SP[b], speed_mode)
                        bcl = bcl + a.speed_coef * ((model.last_speed - lab).abs() * known).sum() / known.sum()
                    bcl = bcl + a.control_coef * torch.nn.functional.cross_entropy(model.last_ctl, JC[b])
                loss = 0.5 * vl + a.bc_coef * bcl
                if not warm:
                    loss = loss + pg - 0.001 * dist.entropy().sum(1).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                stats.append((float(pg), float(vl), float(bcl)))
        recent = episodes[-10:]
        row = {"steps": total, "wall_s": round(time.time() - t0), "episodes": len(episodes), "warmup": warm,
               "mean_return_10": float(np.mean([e["return"] for e in recent])) if recent else None,
               "arrived_10": float(np.mean([e["reason"] == "arrived" for e in recent])) if recent else None,
               "pg": float(np.mean([s[0] for s in stats])), "v": float(np.mean([s[1] for s in stats])),
               "bc": float(np.mean([s[2] for s in stats])), "std": model.log_std[:2].exp().tolist()}  # fmt: skip
        log.append(row)
        print(json.dumps(row), flush=True)
        out = {k: v for k, v in ck.items() if k not in ("model", "log")}  # keeps how it drives: speed, target, detail
        out.update({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "log": log,
                    "episodes": episodes, "init": a.init, "rl_steps": total})  # fmt: skip
        tmp = os.path.join(a.out, "policy.pt.tmp")
        torch.save(out, tmp)
        os.replace(tmp, os.path.join(a.out, "policy.pt"))


if __name__ == "__main__":
    main()
