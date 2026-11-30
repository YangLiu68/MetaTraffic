"""Behaviour cloning on recorded demonstrations (pre-training before RL).

    python -m metatraffic3d.driving.train_bc --data runs/data/demos --out runs/bc --arch transformer

1. Every camera frame goes once through the frozen ImageNet ResNet-18; its 3 x 5 grid of
   512-d features is cached on disk (float16, memory-mapped, one file per episode).
2. ``--arch transformer`` trains DriveFormer (``transformer.py``) on 4-frame histories with
   their real time gaps, predicting the action now plus the next second of controls. Against
   the copycat problem of cloning from histories: rare decisions (gear changes, braking,
   pulling away) are up-weighted and half the samples hide their past states (past motion
   dropout, as in Waymo's ChauffeurNet). Recordings that carry the autopilot's target speed
   (``collect`` stores it) also train the speed-target output (by default the acceleration the
   target asks for: ``transformer.target_output``); a model trained on them drives with it
   through cruise control (``control.py``). Recordings with the junction-control label train an
   auxiliary head on what the next junction asks for (none / green / yellow / red / stop), and
   ``--detail`` adds their lamp-colour detail (``transformer.colour_tokens``) to the image
   tokens: small traffic lights that the frozen ResNet features do not keep, and a light reader
   (a small classifier of the junction-control label from those colours) whose verdict the
   policy gets with the route command. Older recordings
   have no lamp colours (zeros); ``--detail-weight`` draws the ones that do more often.
   ``--blind-wheel`` hides the steering-wheel angle from the policy (it copied it instead of
   reading the road: ``transformer.make_driveformer``); a checkpoint trained so keeps it hidden.
   ``--route`` lets the policy use the route preview that recordings since round 16 carry after the
   route command (``env.route_preview``: the planned path ahead in the car's frame); older ones have
   zeros there. ``--route-weight`` draws the recordings with a preview more often. ``--route-steer``
   steers by the autopilot's pure pursuit on that preview plus a learned correction
   (``transformer.make_driveformer``); the steering loss then counts only where there is a preview.
   That correction is rare (lane changes around fountains, closures and deep water: a few per cent
   of the steps) and an L1 loss settles on the typical value, zero, so it never learned to steer
   round anything. ``--focus`` names recordings whose preview has the lane guidance
   (``EgoTracker.guided_path``, since round 18: there the autopilot leaves the preview only for what
   it sees ahead, not for the turn); their steps where the autopilot departs from pure pursuit on
   the preview by more than ``FOCUS_RESID`` count ``--focus-weight`` times in the steering loss.
   ``--lane-shift`` turns that correction's rare part into a decision: keep the preview's lane or
   drive one lane to its left or right, learned from the path the autopilot steered by (recordings
   with ``exp_route``, see ``transformer.lane_label``); the steering then follows pure pursuit on
   the preview moved over by the recorded decision (``--lane-draw``: draw those recordings more).
   Below ``control.STOP_DOMAIN`` m/s a yes/no output learns whether the autopilot stops
   (``--stop-weight``): waiting at a stop line its target speed sits just inside cruise control's
   hold band, and a regressed target spills over it and creeps across the line. A standstill of
   the autopilot's over ``STUCK_HOLD`` steps, far from a junction, is a flooded dead end it cannot
   leave (fountains are permanent, side streets have one lane), not a wait to copy: those steps
   have no speed label and no lane label (``stuck_holds``); nor do the steps it stands still
   wanting another lane (its path is there but it says stop: blocked, not a wait d22 could tell
   from the camera; it learned 'stop and go right' and stood still at the start of 4 flood routes).
   ``--arch mlp`` trains the earlier concatenate-and-branch model (``policy.py``) on the same
   cache (spatially pooled features of the current frame) as a baseline.
Validation is split by episode.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np

from .control import HOLD, HOLD_SPEED, STOP_DOMAIN
from .env import CMD_DIM, N_CMD
from .jpeg import decode
from .transformer import DETAIL, FEAT, HORIZON, N_TOK, history_index, lane_label, target_output

FOCUS_RESID = 0.05  # steering (of full lock) the autopilot departs from pure pursuit by on a --focus step
STUCK_HOLD = 300  # steps (30 s): a standstill the autopilot holds this long ...
STUCK_DIST = 30.0  # m: ... this far from the next junction is a dead end, not a wait


def stuck_holds(v: np.ndarray, target: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Steps of an episode where the autopilot says stop (its target below the hold band, the car
    below ``control.STOP_DOMAIN``: under DAgger the policy may creep meanwhile) for over ``STUCK_HOLD``
    steps with the next junction (``dist``, m) over ``STUCK_DIST`` m away, i.e. stuck: copying them
    taught d20 / d21 to stand still at the start of a route (3 flood routes)."""
    hold = (v < STOP_DOMAIN) & (np.nan_to_num(target, nan=1.0) < HOLD)
    edges = np.diff(np.r_[0, hold.astype(np.int8), 0])
    out = np.zeros(len(v), bool)
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if b - a > STUCK_HOLD and np.median(dist[a:b]) > STUCK_DIST:
            out[a:b] = True
    return out


def peak_memory_gb() -> float:
    """Peak physical footprint of this process so far (includes MPS memory on macOS)."""
    try:
        import ctypes
        import ctypes.util

        lib = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
        buf = ctypes.create_string_buffer(512)
        if lib.proc_pid_rusage(os.getpid(), 4, buf) == 0:  # rusage_info_v4.ri_lifetime_max_phys_footprint
            return int.from_bytes(buf.raw[240:248], "little") / 1e9
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def cache_key(path: str, cache_dir: str) -> str:
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return os.path.join(cache_dir, f"{folder}__" + os.path.basename(path).replace(".npz", ".tok.npy"))


def cache_fresh(path: str, cache_dir: str) -> bool:
    key = cache_key(path, cache_dir)
    return os.path.exists(key) and os.path.getmtime(key) >= os.path.getmtime(path)


def cache_features(path: str, enc, cache_dir: str, batch: int = 64) -> np.ndarray:
    """(T, N, 15, 512) float16 memmap of an episode's spatial features (computed once)."""
    key = cache_key(path, cache_dir)
    if not cache_fresh(path, cache_dir):
        z = np.load(path)
        jpeg, off, n = z["jpeg"].tobytes(), z["offsets"], int(z["n_cams"])
        frames = [decode(jpeg[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
        t = len(frames) // n
        imgs = np.stack(frames).reshape(t, n, *frames[0].shape)
        tmp = key[:-4] + ".tmp.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(t, n, N_TOK, FEAT))
        for i in range(0, t, batch):
            out[i:i + batch] = enc(imgs[i:i + batch]).cpu().numpy().astype(np.float16)
        out.flush()
        del out
        os.replace(tmp, key)
    return np.load(key, mmap_mode="r")


class Demos:
    def __init__(self, files: list[str], enc, cache_dir: str, detail: bool = False, focus=frozenset()) -> None:
        self.eps = []
        self.detail = detail
        for f in files:
            z = np.load(f)
            n = len(z["state"])  # recordings older than the target-speed label have none (NaN)
            speed = z["speed"].astype(np.float32) if "speed" in z.files else np.full(n, np.nan, np.float32)
            jct = z["ctl"].astype(np.int64) if "ctl" in z.files else np.full(n, -1, np.int64)  # -1: not recorded
            cmd = np.zeros((n, CMD_DIM), np.float32)  # recordings older than the route preview: zeros there
            cmd[:, : z["command"].shape[1]] = z["command"]
            v = z["state"][:, 0] * 15.0
            stuck = stuck_holds(v, speed, cmd[:, N_CMD - 1] * 100.0)
            self.eps.append({"raw": cache_features(f, enc, cache_dir), "state": z["state"].astype(np.float32),
                             "command": cmd, "control": z["control"].astype(np.float32),
                             "gear": z["gear"].astype(np.int64), "speed": speed, "jct": jct})  # fmt: skip
            self.eps[-1]["route"] = z["command"].shape[1] > N_CMD
            # the lane decision the autopilot drove by (-1: not recorded; recordings before the path label)
            rec = "exp_route" in z.files and self.eps[-1]["route"]
            lane = lane_label(cmd, z["exp_route"]) if rec else np.full(n, -1, np.int64)
            blocked = (v < HOLD_SPEED) & (np.nan_to_num(speed, nan=1.0) < HOLD) & (lane > 0)
            speed[stuck | blocked] = np.nan
            lane[stuck | blocked] = -1
            self.eps[-1]["lane"] = lane
            self.eps[-1]["lane_rec"] = rec
            self.eps[-1]["focus"] = f in focus
            if detail and "colour" in z.files:  # lamp colours (recordings older than them: zeros)
                self.eps[-1]["det"] = z["colour"]
        self.items = np.array([(e, t) for e, ep in enumerate(self.eps) for t in range(len(ep["state"]))])
        self.has_speed = any(np.isfinite(ep["speed"]).any() for ep in self.eps)

    def sample_tokens(self, n: int, rng) -> np.ndarray:
        rows = self.items[rng.choice(len(self.items), size=min(n, len(self.items)), replace=False)]
        return np.concatenate([np.asarray(self.eps[e]["raw"][t], np.float32).reshape(-1, FEAT) for e, t in rows])

    def compress(self, pca) -> None:
        """Project every cached feature with ``pca`` and keep the result in RAM (float16)."""
        for ep in self.eps:
            raw = ep.pop("raw")
            out = np.empty(raw.shape[:3] + (pca.comp.shape[0],), np.float16)
            for i in range(0, len(raw), 256):
                out[i:i + 256] = pca(np.asarray(raw[i:i + 256])).astype(np.float16)
            ep["feat"] = out

    def batch(self, items: np.ndarray, arch: str) -> dict:
        out: dict[str, list] = {k: [] for k in ("img", "ages", "states", "cmd", "ctl", "gear", "speed", "jct", "chunk", "mask", "det", "focus", "lane")}
        for e, t in items:
            ep = self.eps[e]
            T = len(ep["state"])
            if arch == "transformer":
                idx, ages = history_index(int(t))
                out["img"].append(np.asarray(ep["feat"][idx], np.float32))
                out["ages"].append(ages.astype(np.float32))
                out["states"].append(ep["state"][idx])
                if self.detail:
                    det = ep.get("det")
                    out["det"].append(det[idx].astype(np.float32) / 255.0 if det is not None else
                                      np.zeros((len(idx),) + ep["feat"].shape[1:3] + (DETAIL,), np.float32))  # fmt: skip
            else:
                out["img"].append(np.asarray(ep["feat"][t], np.float32).mean(axis=1))  # pooled = ResNet avgpool
                out["states"].append(ep["state"][t])
            out["cmd"].append(ep["command"][t])
            out["ctl"].append(ep["control"][t])
            out["gear"].append(ep["gear"][t])
            out["speed"].append(ep["speed"][t])
            out["jct"].append(ep["jct"][t])
            out["focus"].append(np.float32(ep["focus"]))
            out["lane"].append(ep["lane"][t])
            fut = np.arange(t + 1, t + 1 + HORIZON)
            out["chunk"].append(ep["control"][np.minimum(fut, T - 1)])
            out["mask"].append((fut < T).astype(np.float32))
        return {k: np.stack(v) for k, v in out.items() if v}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", default=["runs/data/demos"])
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--arch", choices=["transformer", "mlp"], default="transformer")
    ap.add_argument("--cache", default="runs/features")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--chunk-weight", type=float, default=0.5)
    ap.add_argument("--speed-weight", type=float, default=2.0, help="weight of the speed-target loss")
    ap.add_argument("--detail", action="store_true",
                    help="add lamp-colour detail to the image tokens (transformer.colour_tokens): small lights")
    ap.add_argument("--control-weight", type=float, default=0.5,
                    help="weight of the auxiliary loss: what the next junction asks for (light colour / stop)")
    ap.add_argument("--stop-weight", type=float, default=1.0,
                    help="weight of the yes/no stop output below control.STOP_DOMAIN m/s (0 = not trained)")
    ap.add_argument("--speed-target", choices=["accel", "speed"], default="accel",
                    help="what the speed-target output learns (see transformer.target_output)")
    ap.add_argument("--light-lr", type=float, default=10.0, help="learning-rate multiple of the light reader")
    ap.add_argument("--detail-weight", type=float, default=1.0,
                    help="with --detail: draw steps of recordings that have lamp colours this many times as often")
    ap.add_argument("--blind-wheel", action="store_true",
                    help="hide the steering-wheel angle from the policy (kept on when --init was trained so)")
    ap.add_argument("--route", action="store_true",
                    help="use the route preview in the command vector (kept on when --init was trained so)")
    ap.add_argument("--route-steer", action="store_true",
                    help="steer by pure pursuit on the route preview plus a learned correction (implies --route; "
                         "kept on when --init was trained so); steering is learned on recordings with the preview")
    ap.add_argument("--route-weight", type=float, default=1.0,
                    help="draw steps of recordings that have the route preview this many times as often")
    ap.add_argument("--focus", nargs="*", default=[],
                    help="with --route-steer: data directories (also in --data) whose route preview has the lane "
                         "guidance; where the autopilot departs from pure pursuit there, the steering counts more")
    ap.add_argument("--focus-weight", type=float, default=5.0, help="weight of those steps in the steering loss")
    ap.add_argument("--lane-shift", action="store_true",
                    help="with --route-steer: a keep / one lane left / one lane right decision steers pure pursuit on "
                         "the preview moved over a lane (kept on when --init was trained so)")
    ap.add_argument("--lane-weight", type=float, default=1.0, help="weight of the lane decision's cross-entropy")
    ap.add_argument("--lane-lr", type=float, default=10.0,
                    help="learning-rate multiple of the lane decision's head (it starts from zeros: at the trunk's "
                         "fine-tuning rate it stayed near its start, saying 'keep' with 80-90%% everywhere)")
    ap.add_argument("--lane-draw", type=float, default=1.0,
                    help="draw steps of recordings with the lane decision label this many times as often")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--pca", type=int, default=64, help="compress backbone features to this many dims")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--init", default=None, help="warm start from this checkpoint (keeps its PCA and val episodes)")
    ap.add_argument("--no-keyframes", action="store_true", help="do not up-weight gear changes / braking")
    ap.add_argument("--motion-dropout", type=float, default=0.5,
                    help="share of training samples whose past states are hidden (ChauffeurNet's past motion dropout)")
    a = ap.parse_args(argv)
    import torch

    from .policy import bc_loss, device, keyframe_weights, make_head
    from .transformer import PCA, SpatialEncoder, chunk_loss, lane_decision, load_weights, make_driveformer

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    dev = device() if a.device == "auto" else torch.device(a.device)
    files = sorted(f for d in a.data for f in glob.glob(os.path.join(d, "*.npz")))
    focus = frozenset(f for d in a.focus for f in glob.glob(os.path.join(d, "*.npz"))) & frozenset(files)
    # the backbone is only needed for episodes whose features are not cached yet
    enc = None if all(cache_fresh(f, a.cache) for f in files) else SpatialEncoder(device())
    rng = np.random.default_rng(0)
    init = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None
    if init is not None:  # keep the old validation episodes; split only the new ones
        old = set(init["train_files"]) | set(init["val_files"])
        new = [f for f in files if f not in old]
        order = rng.permutation(len(new))
        val_files = sorted([f for f in init["val_files"] if f in files] +
                           [new[i] for i in order[:int(round(len(new) * a.val))]])  # fmt: skip
        a.pca = init["feat_dim"]
    else:
        order = rng.permutation(len(files))
        n_val = max(1, int(round(len(files) * a.val)))
        val_files = [files[i] for i in sorted(order[:n_val])]
    tr_files = [f for f in files if f not in val_files]
    t0 = time.time()
    tr, va = Demos(tr_files, enc, a.cache, a.detail, focus), Demos(val_files, enc, a.cache, a.detail, focus)
    if enc is not None:
        del enc
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()  # give back the memory the backbone used for feature extraction
    if init is not None:
        pca = PCA(init["pca_mean"], init["pca_comp"])
        pca.explained = float(init.get("pca_explained", float("nan")))
    else:
        pca = PCA.fit(tr.sample_tokens(800, rng), a.pca)
    tr.compress(pca)
    va.compress(pca)
    print(f"features ready in {time.time() - t0:.0f}s: {len(tr.items)} train / {len(va.items)} val steps "
          f"({len(tr_files)}/{len(val_files)} episodes) on {dev}; PCA {FEAT}->{a.pca} "
          f"{'from --init' if math.isnan(pca.explained) else f'keeps {pca.explained:.1%} of the variance'}; "
          f"peak memory {peak_memory_gb():.2f} GB", flush=True)  # fmt: skip
    n_cams = tr.eps[0]["feat"].shape[1]
    a.blind_wheel = a.blind_wheel or bool(init is not None and init.get("blind_wheel"))
    a.route_steer = a.route_steer or bool(init is not None and init.get("route_steer"))
    route_dim = CMD_DIM - N_CMD if a.route or a.route_steer or (init is not None and init.get("route")) else 0
    a.lane_shift = (a.lane_shift or bool(init is not None and init.get("lane_shift"))) and a.route_steer
    stop_head = a.arch == "transformer" and tr.has_speed and a.stop_weight > 0  # drives with it (policy.py)
    model = (make_driveformer(n_cams, feat_dim=a.pca, detail_dim=DETAIL if a.detail else 0, blind_wheel=a.blind_wheel,
                              route_dim=route_dim, route_steer=a.route_steer, lane_shift=a.lane_shift)
             if a.arch == "transformer"
             else make_head(n_cams, feat_dim=a.pca)).to(dev)  # fmt: skip
    if init is not None:
        assert init["arch"] == a.arch, f"--init is a {init['arch']} checkpoint"
        if a.arch == "transformer":
            load_weights(model, init["model"])
            if model.route_steer and not init.get("route_steer"):
                with torch.no_grad():  # its steering output becomes a correction: start from pure pursuit
                    model.act_head.weight[0].zero_()
                    model.act_head.bias[0].zero_()
        else:
            model.load_state_dict(init["model"])
    n_params = sum(p.numel() for p in model.parameters())
    # the light reader (models with detail) and the lane decision's head are small classifiers that start
    # from scratch: higher rates
    light = [p for n, p in model.named_parameters() if n.startswith("light.")]
    lane = [p for n, p in model.named_parameters() if n.startswith("lane_head.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("light.", "lane_head."))]
    groups, max_lr = [{"params": rest}], [a.lr]
    for part, mult in ((light, a.light_lr), (lane, a.lane_lr)):
        if part:
            groups.append({"params": part, "lr": a.lr * mult})
            max_lr.append(a.lr * mult)
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=1e-2 if a.arch == "transformer" else 1e-4)
    steps_per_epoch = len(tr.items) // a.batch
    if a.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, a.max_steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=a.epochs * steps_per_epoch, pct_start=0.1)

    def run(b: dict, train: bool):
        tt = {k: torch.as_tensor(v, device=dev) for k, v in b.items()}
        img = tt["img"] + (0.05 * torch.randn_like(tt["img"]) if train else 0.0)
        now = tt["states"][:, -1] if a.arch == "transformer" else tt["states"]
        w_ctl, w_gear = (None, None) if a.no_keyframes else keyframe_weights(now, tt["ctl"], tt["gear"])
        if a.arch == "transformer":
            states = tt["states"]
            if train and a.motion_dropout > 0:
                # past motion dropout (Waymo's ChauffeurNet): for some samples the older state tokens just
                # repeat the current one, so the policy cannot simply continue its own past speed / gear
                hide = torch.rand(states.shape[0], device=dev) < a.motion_dropout
                states = torch.where(hide[:, None, None], states[:, -1:].expand_as(states), states)
            # models with the lane decision steer by the recorded one (teacher forcing)
            mean, gl, chunk, _ = model(img, tt["ages"], states, tt["cmd"], tt.get("det"),
                                       lane=tt["lane"] if model.lane_shift else None)
        else:
            mean, gl, _ = model(img, tt["states"], tt["cmd"])
        has_route = (tt["cmd"][:, N_CMD:].abs().sum(1) > 0).float()
        steer_mask = has_route if a.arch == "transformer" and model.route_steer else None
        w_steer, off = None, None
        if steer_mask is not None:  # where the autopilot leaves the lane-guided preview (see --focus)
            off = tt["focus"] * has_route * ((tt["ctl"][:, 0] - model.last_pursuit).abs() > FOCUS_RESID).float()
            w_steer = 1.0 + (a.focus_weight - 1.0) * off
        loss, m = bc_loss(mean, gl, tt["ctl"], tt["gear"], w_ctl, w_gear, pedal_logits=model.last_pedal_logits,
                          steer_mask=steer_mask, w_steer=w_steer)
        if not train and steer_mask is not None:  # pure pursuit alone vs with the learned correction
            m["n_route"] = float(has_route.sum())
            m["err_pursuit"] = float(((model.last_pursuit - tt["ctl"][:, 0]).abs() * has_route).sum())
            m["err_route_steer"] = float(((mean[:, 0] - tt["ctl"][:, 0]).abs() * has_route).sum())
            m["n_focus"] = float(off.sum())  # ... and where the autopilot leaves the guided preview
            m["err_focus_pursuit"] = float(((model.last_pursuit - tt["ctl"][:, 0]).abs() * off).sum())
            m["err_focus"] = float(((mean[:, 0] - tt["ctl"][:, 0]).abs() * off).sum())
        if not train:  # counts for the rare decisions (turned into rates per epoch)
            shift = tt["gear"] != now[:, 2:9].argmax(1)
            moving_brake = (tt["ctl"][:, 2] > 0.1) & (now[:, 0] * 15.0 > 1.0)
            m["n_shift"] = float(shift.sum())
            m["hit_shift"] = float(((gl.argmax(1) == tt["gear"]) & shift).sum())
            m["n_brake"] = float(moving_brake.sum())
            m["err_brake"] = float(((mean[:, 2] - tt["ctl"][:, 2]).abs() * moving_brake).sum())
        if a.arch == "transformer" and model.lane_shift:
            known = tt["lane"] >= 0
            if known.any():
                ce = torch.nn.functional.cross_entropy(model.last_lane, tt["lane"].clamp(min=0), reduction="none")
                loss = loss + a.lane_weight * (ce * known.float()).sum() / known.sum()
                if not train:  # the decision it would drive by (lane_decision) against the recorded one
                    said = lane_decision(model.last_lane, tt["cmd"][:, N_CMD - 1] * 100.0)
                    m["n_lane"] = float(known.sum())
                    m["err_lane"] = float((ce * known.float()).sum())
                    m["n_move"] = float((known & (tt["lane"] > 0)).sum())
                    m["hit_move"] = float((known & (tt["lane"] > 0) & (said == tt["lane"])).sum())
                    m["said_move"] = float((known & (said > 0)).sum())
                    m["false_move"] = float((known & (said > 0) & (said != tt["lane"])).sum())
        if a.arch == "transformer":
            lc = chunk_loss(chunk, tt["chunk"], tt["mask"])
            m["chunk_l1"] = float(lc)
            loss = loss + a.chunk_weight * lc
            known = torch.isfinite(tt["speed"])
            if known.any():  # speed target, where the recording has it (pulling away and braking count more)
                label = target_output(torch.nan_to_num(tt["speed"]), now[:, 0] * 15.0, a.speed_target)
                err = (model.last_speed - label).abs()
                w = known.float() * (w_ctl if w_ctl is not None else 1.0)
                loss = loss + a.speed_weight * (err * w).sum() / known.sum()
                if not train:
                    m["n_speed"] = float(known.sum())
                    m["err_speed"] = float((err * known.float()).sum())
                v_now = now[:, 0] * 15.0
                slow = known & (v_now < STOP_DOMAIN)
                if a.stop_weight > 0 and slow.any():  # slow or stopped: does the autopilot stop here?
                    stop = (torch.nan_to_num(tt["speed"]) < HOLD).float()
                    bce = torch.nn.functional.binary_cross_entropy_with_logits(model.last_hold, stop, reduction="none")
                    loss = loss + a.stop_weight * (bce * slow.float()).sum() / slow.sum()
                    if not train:  # at a standstill, where it decides between holding and moving off
                        still = known & (v_now < HOLD_SPEED)
                        said = model.last_hold > 0.0
                        m["n_hold"] = float((still & (stop > 0)).sum())
                        m["hit_hold"] = float((still & (stop > 0) & said).sum())
                        m["n_go"] = float((still & (stop == 0)).sum())
                        m["hit_go"] = float((still & (stop == 0) & ~said).sum())
            seen = tt["jct"] >= 0
            if seen.any() and a.control_weight > 0:  # what the next junction asks for, where recorded
                ce = torch.nn.functional.cross_entropy(model.last_ctl, tt["jct"].clamp(min=0), reduction="none")
                loss = loss + a.control_weight * (ce * seen.float()).sum() / seen.sum()
                if not train:
                    hit = (model.last_ctl.argmax(1) == tt["jct"]) & seen
                    red = (tt["jct"] == 3) & seen
                    m["n_jct"], m["hit_jct"] = float(seen.sum()), float(hit.sum())
                    m["n_red"], m["hit_red"] = float(red.sum()), float((hit & red).sum())
        return loss, m

    vidx = np.sort(np.random.default_rng(1).permutation(len(va.items))[:6000])  # fixed spread-out val subset
    pick, w = None, np.ones(len(tr.items))
    for on, key, mult, what in ((a.detail, "det", a.detail_weight, "lamp colours"),
                                (route_dim, "route", a.route_weight, "the route preview"),
                                (a.lane_shift, "lane_rec", a.lane_draw, "the lane decision")):
        if on and mult != 1.0:
            has = np.array([bool(ep.get(key)) if key in ("route", "lane_rec") else key in ep for ep in tr.eps])
            has = has[tr.items[:, 0]]
            w = w * np.where(has, mult, 1.0)
            pick = w / w.sum()
            print(f"recordings with {what}: {has.mean():.1%} of the steps, {(pick * has).sum():.1%} of the draws",
                  flush=True)
    log, best = [], (1e9, None)
    for epoch in range(a.epochs):
        model.train()
        if pick is None:
            perm = rng.permutation(len(tr.items))[: steps_per_epoch * a.batch]
        else:  # weighted draw (with replacement) toward the recordings with lamp colours
            perm = rng.choice(len(tr.items), size=steps_per_epoch * a.batch, p=pick)
        tot = 0.0
        for i in range(steps_per_epoch):
            loss, _ = run(tr.batch(tr.items[perm[i * a.batch:(i + 1) * a.batch]], a.arch), True)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss)
        model.eval()
        vl, vm, nb = 0.0, {}, 0
        with torch.no_grad():
            for i in range(0, len(vidx), a.batch):
                loss, m = run(va.batch(va.items[vidx[i:i + a.batch]], a.arch), False)
                vl += float(loss)
                for k, v in m.items():
                    vm[k] = vm.get(k, 0.0) + v
                nb += 1
        counts = {k: vm.pop(k, 0.0) for k in ("n_shift", "hit_shift", "n_brake", "err_brake", "n_speed", "err_speed",
                                              "n_jct", "hit_jct", "n_red", "hit_red", "n_hold", "hit_hold",
                                              "n_go", "hit_go", "n_route", "err_pursuit", "err_route_steer",
                                              "n_focus", "err_focus_pursuit", "err_focus",
                                              "n_lane", "err_lane", "n_move", "hit_move", "said_move", "false_move")}  # fmt: skip
        row = {"epoch": epoch, "train_loss": tot / max(steps_per_epoch, 1), "val_loss": vl / nb,
               **{k: v / nb for k, v in vm.items()},
               "shift_acc": counts["hit_shift"] / max(counts["n_shift"], 1.0), "n_shift": int(counts["n_shift"]),
               "brake_moving_l1": counts["err_brake"] / max(counts["n_brake"], 1.0),
               "target_l1": counts["err_speed"] / max(counts["n_speed"], 1.0), "n_speed": int(counts["n_speed"]),
               "control_acc": counts["hit_jct"] / max(counts["n_jct"], 1.0), "red_recall": counts["hit_red"] / max(counts["n_red"], 1.0),
               "n_red": int(counts["n_red"]),
               "hold_recall": counts["hit_hold"] / max(counts["n_hold"], 1.0), "n_hold": int(counts["n_hold"]),
               "pursuit_l1": counts["err_pursuit"] / max(counts["n_route"], 1.0),
               "route_steer_l1": counts["err_route_steer"] / max(counts["n_route"], 1.0), "n_route": int(counts["n_route"]),
               "focus_pursuit_l1": counts["err_focus_pursuit"] / max(counts["n_focus"], 1.0),
               "focus_steer_l1": counts["err_focus"] / max(counts["n_focus"], 1.0), "n_focus": int(counts["n_focus"]),
               "go_recall": counts["hit_go"] / max(counts["n_go"], 1.0), "n_go": int(counts["n_go"]),
               "move_recall": counts["hit_move"] / max(counts["n_move"], 1.0), "n_move": int(counts["n_move"]),
               "move_precision": 1.0 - counts["false_move"] / max(counts["said_move"], 1.0),
               "n_lane": int(counts["n_lane"]), "lane_ce": counts["err_lane"] / max(counts["n_lane"], 1.0),
               "wall_s": round(time.time() - t0), "peak_gb": round(peak_memory_gb(), 2)}  # fmt: skip
        if dev.type == "mps":
            torch.mps.empty_cache()
        log.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        if row["val_loss"] < best[0]:
            best = (row["val_loss"], {k: v.detach().cpu() for k, v in model.state_dict().items()})
        # save the best weights so far after every epoch, so an interrupted run still leaves a policy
        tmp = os.path.join(a.out, "policy.pt.tmp")
        torch.save({"arch": a.arch, "model": best[1], "n_cams": n_cams, "pretrained": True, "log": log,
                    "feat_dim": a.pca, "pca_mean": pca.mean, "pca_comp": pca.comp, "pca_explained": pca.explained,
                    "epochs_done": epoch + 1, "init": a.init, "speed": a.arch == "transformer" and tr.has_speed,
                    "target": a.speed_target, "detail": DETAIL if a.detail else 0, "blind_wheel": a.blind_wheel,
                    "stop_head": stop_head,
                    "route": route_dim, "route_steer": a.route_steer, "lane_shift": a.lane_shift,
                    "params": n_params, "train_files": tr_files, "val_files": val_files}, tmp)  # fmt: skip
        os.replace(tmp, os.path.join(a.out, "policy.pt"))
    print(f"saved {a.out}/policy.pt ({a.arch}, {n_params / 1e6:.2f} M params, best val {best[0]:.4f})")


if __name__ == "__main__":
    main()
