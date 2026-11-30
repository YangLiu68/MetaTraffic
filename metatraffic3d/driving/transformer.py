"""DriveFormer: a time-aware multi-camera transformer policy (Wayformer-style token fusion).

Every input becomes a token in one sequence:

* image tokens: each camera frame -> frozen ImageNet ResNet-18 -> a 3 x 5 grid of 512-d
  features (15 tokens per camera, so *where* things are in the image is kept);
* history: the last ``HIST`` frames, ``STRIDE`` control steps apart (default 4 frames, 0.2 s
  apart = 0.6 s), for every camera;
* a state token per history frame (speed, rpm, gear, steering, slope, shifting);
* one route-command token (follow / left / right / straight / U-turn / arrive + distance);
* three learned query tokens: action, future-action chunk, value.

Time awareness: image and state tokens get a Fourier embedding of their *age in seconds*
(how long ago the frame was captured; the first frames of an episode repeat the oldest
available frame with its true, smaller age), plus camera, image-position and token-type
embeddings. A pre-norm transformer encoder mixes everything; the query tokens read out

* the action now: steer (tanh), throttle and brake (sigmoid), gear logits (R N 1-5), and the
  speed target behind the pedals (``target_output``); a checkpoint trained on speed targets
  drives with it through the autopilot's cruise control and gearbox (``control.py``) and uses
  the pedal and gear outputs only as auxiliary targets;
* what the next junction asks for (none / green / yellow / red / stop): an auxiliary target that
  makes the action token look for the light that matters, not just copy what the car is doing;
* a chunk of the next ``HORIZON`` controls (1 s) - an auxiliary, trajectory-like target that
  makes the policy plan ahead and keeps successive actions consistent;
* a value estimate for RL fine-tuning.
"""

from __future__ import annotations

import math

import numpy as np

HIST = 4
STRIDE = 2
HORIZON = 10
GRID = (3, 5)  # ResNet-18 layer4 grid for 96 x 160 images
N_TOK = GRID[0] * GRID[1]
FEAT = 512
DETAIL = 12  # lamp-colour detail per image token: 2 x 2 sub-cells x (red, green, amber), see colour_tokens
DT = 0.1
SPEED_SCALE = 10.0  # m/s per unit of the speed-target output when it is a target speed
ACCEL_SCALE = 2.0  # m/s^2 per unit when it is a target acceleration
N_CONTROL = 5  # env.CONTROL_AHEAD: none, green, yellow, red, stop
WHEEL = 9  # index of the steering-wheel angle in the state vector (env._observe)
# parts missing from older checkpoints (they start untrained): the speed target, the junction-control
# probe, the detail-token projection and the light reader with its input to the policy (both
# projections start at zero, so a warm start drives as before)
NEW_PARTS = ("speed_head.", "ctl_head.", "det_proj.", "light.", "light_proj.", "route_proj.", "hold_head.", "lane_head.")
# the lane decision (models with ``lane_shift``): keep the preview's lane, or drive one lane to its left / right
LANE_W = 3.5  # m between lane centres where there is more than one lane each way (config.MAIN)
LANE_NEAR = (1, 2, 3)  # preview points (5, 10, 15 m) where the autopilot's path is compared with the preview
LANE_MIN_DIST = 15.0  # m to the next junction: closer, the lanes end in turns and the paths are not comparable
LANE_CONF = 0.6  # probability the decision needs to move over a lane ...
LANE_KEEP_CONF = 0.4  # ... and to stay over once moving (TransformerRunner)
# m/s a move with ``--lane-move`` needs to start: the autopilot starts 1 of its ~150 moves in the lane-labelled
# recordings below 1 m/s (none in 0.6-1), and standing at the start of a route the lane head is unsure
LANE_MIN_SPEED = 0.8
# s without a move (``evaluate --map-side``) before a wish for a side the map has no lane on counts towards a move to
# the other side: flood 6:0 wished left (0.24) with a fountain dead ahead and only a lane on the right and drove over
# it; letting the map pick the side outright (6aca0d9) took that route from 53% to 71%, but just after a move into the
# outer lane the leftover wish sent the car straight back (2:0, into deep water, 0 s after the move ended)
MAP_SIDE_REST = 5.0


def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


def history_index(t: int, hist: int = HIST, stride: int = STRIDE) -> tuple[np.ndarray, np.ndarray]:
    """Frame indices (oldest first) and their ages in seconds for step ``t`` of an episode."""
    idx = np.array([max(t - k * stride, 0) for k in range(hist - 1, -1, -1)])
    return idx, (t - idx) * DT


class SpatialEncoder:
    """Images (B, N, H, W, 3) uint8 -> tokens (B, N, 15, 512) with frozen ImageNet ResNet-18."""

    def __init__(self, dev=None) -> None:
        import torchvision

        torch, nn = _torch()
        from .policy import device

        self.dev = dev or device()
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.net = nn.Sequential(*list(net.children())[:-2]).to(self.dev).eval()  # up to layer4
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, images: np.ndarray):
        torch, _ = _torch()
        b, n, h, w, _ = images.shape
        x = torch.as_tensor(np.ascontiguousarray(images).reshape(b * n, h, w, 3), device=self.dev)
        x = (x.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std
        with torch.no_grad():
            f = self.net(x)  # (b*n, 512, 3, 5)
        return f.flatten(2).transpose(1, 2).reshape(b, n, -1, FEAT)


def colour_tokens(images: np.ndarray) -> np.ndarray:
    """Lamp-colour detail of camera frames (..., H, W, 3) uint8 -> (..., 15, DETAIL) uint8.

    For each of the 3 x 5 image-token cells, split 2 x 2, the strongest red, green and amber
    pixel (how much that colour stands out of the other channels). A lit traffic lamp 25 m ahead
    is 2-4 pixels at 160 x 96: the frozen ResNet's layer4 averages it away (a linear probe on
    those features reads the light no better than 63% on unseen maps; on these, 91%). JPEG's
    colour subsampling wipes it out too, so ``collect`` stores them from the raw frames."""
    *lead, h, w, _ = images.shape
    gh, gw = GRID[0] * 2, GRID[1] * 2
    im = images[..., : h // gh * gh, : w // gw * gw, :].astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    red = np.clip(r - np.maximum(g, b), 0, 255)
    green = np.clip(g - r, 0, 255) * (g > 128)
    amber = np.clip(np.minimum(r, g) - b, 0, 255) * (r > 150)
    c = np.stack([red, green, amber], -1).reshape(*lead, gh, h // gh, gw, w // gw, 3).max(axis=(-4, -2))
    # (..., 6, 10, 3) -> cells (3, 5), each with its 2 x 2 sub-cells x 3 colours
    c = c.reshape(*lead, GRID[0], 2, GRID[1], 2, 3)
    c = np.moveaxis(c, -4, -3).reshape(*lead, N_TOK, DETAIL)
    return c.astype(np.uint8)


def make_driveformer(n_cams: int = 4, d: int = 256, layers: int = 4, heads: int = 8, state_dim: int = 12,
                     cmd_dim: int = 7, n_gears: int = 7, feat_dim: int = FEAT, detail_dim: int = 0,
                     blind_wheel: bool = False, route_dim: int = 0, route_steer: bool = False,
                     lane_shift: bool = False):  # fmt: skip
    """``blind_wheel``: hide the steering-wheel angle (state[9]) from the policy. The expert steers
    smoothly, so the angle the wheel already has predicts the next steering label well, and a model
    that sees it leans on it: d14 moved its steering 0.4 per unit of wheel angle given and, in bends
    (label 0.49), steered 0.28 (0.21 from the images alone), under-steering into parked cars
    (copycat; the speed target had the same problem with the speedometer, see ``target_output``).

    ``route_dim``: the command vector carries a route preview after its first ``cmd_dim`` entries
    (``env.route_preview``: the planned path ahead in the car's frame, as a navigation map shows it).
    A small MLP adds it to the command token; recordings older than the preview have zeros there and
    add nothing. Without it the policy knew only "left in 40 m": it under-steered where the lane bends
    and turned in early.

    ``route_steer``: steer by the autopilot's own pure pursuit on the route preview (``route_pursuit``)
    plus a learned correction, tanh(atanh(pursuit) + output). Pure pursuit on the preview alone matches
    the autopilot's steering labels to 0.017 (mean error; 0.04 in bends), while d16, which had the
    preview as an input, stayed at 0.07 and steered bends at half the label: it barely used it. The
    cameras are left with what the map cannot know: lane changes around fountains, closures and
    stopped cars. Where there is no preview (older recordings) the pursuit term is 0.

    ``lane_shift`` (with ``route_steer``): a decision, keep the preview's lane or drive one lane to
    its left or right (``lane_head``, logits; label ``lane_label``), and pure pursuit on the preview
    moved over by ``LANE_W`` with the autopilot's lane-change look-ahead. The autopilot leaves the
    preview for a few seconds at a time (a lane change round a fountain or kerbside water); a
    correction learned with L1 settles on the median, no change, unless it is sure, so it never
    moved over. Training feeds the recorded decision (teacher forcing; ``lane``), driving the model's
    own when it is sure (``LANE_CONF``), never within ``LANE_MIN_DIST`` of a junction."""
    torch, nn = _torch()

    class DriveFormer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.img_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
            self.detail_dim = detail_dim
            if detail_dim:  # lamp-colour detail is added to every camera's image tokens (same grid cells)
                self.det_proj = nn.Linear(detail_dim, d)  # no LayerNorm: how bright a lamp is matters
                nn.init.zeros_(self.det_proj.weight)
                nn.init.zeros_(self.det_proj.bias)
                # light reader: a small classifier of what the next junction asks for (none / green /
                # yellow / red / stop) from the lamp colours of the whole history and the speed, trained
                # on that label alone; the policy gets its probabilities with the route command. Read
                # through the transformer's action query the label reached 77% (red 61%) on unseen
                # episodes; read directly from the colours, 89% (red 87%, 98% within 5 m of the line).
                self.light = nn.Sequential(nn.Linear(HIST * n_cams * N_TOK * detail_dim + 1, 512), nn.ReLU(),
                                           nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, N_CONTROL))  # fmt: skip
                self.light_proj = nn.Linear(N_CONTROL, d)
                nn.init.zeros_(self.light_proj.weight)
                nn.init.zeros_(self.light_proj.bias)
            self.cam_emb = nn.Embedding(n_cams, d)
            self.pos_emb = nn.Embedding(N_TOK, d)
            self.type_emb = nn.Embedding(5, d)  # image, state, command, action/chunk query, value query
            self.register_buffer("freqs", torch.tensor([2.0 ** k for k in range(-2, 6)]) * math.pi)
            self.time_proj = nn.Linear(16, d)
            self.state_proj = nn.Linear(state_dim, d)
            self.cmd_proj = nn.Linear(cmd_dim, d)
            self.cmd_dim, self.route_dim = cmd_dim, route_dim
            if route_dim:
                self.route_proj = nn.Sequential(nn.Linear(route_dim, 128), nn.ReLU(), nn.Linear(128, d))
                nn.init.zeros_(self.route_proj[2].weight)  # a warm start drives as before until it learns
                nn.init.zeros_(self.route_proj[2].bias)
            self.queries = nn.Parameter(torch.randn(3, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.act_head = nn.Linear(d, 3 + n_gears)
            self.speed_head = nn.Linear(d, 1)
            self.hold_head = nn.Linear(d, 1)  # slow or stopped: does the autopilot stop here? (logit; control.py)
            self.ctl_head = nn.Linear(d, N_CONTROL)  # auxiliary: what the next junction asks for (light colour / stop)
            self.chunk_head = nn.Linear(d, HORIZON * 3)
            self.value_head = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 1))
            self.log_std = nn.Parameter(torch.full((3,), -1.6))
            self.n_cams = n_cams
            self.blind_wheel = blind_wheel
            self.route_steer = route_steer and route_dim > 0
            self.lane_shift = lane_shift and self.route_steer
            self.lane_move = None  # set by TransformerRunner: lane_decision's ``move`` ...
            self.lane_beside = None  # ... and ``beside``
            self.lane_fresh = None  # ... and ``fresh``
            self.guide_look = None  # set by TransformerRunner: (B,) 1 where the preview is guided over a lane (obs["guided"])
            if self.lane_shift:
                self.lane_head = nn.Linear(d, 3)  # keep / one lane left / one lane right (logits)
                nn.init.zeros_(self.lane_head.weight)  # a warm start keeps its lane until it learns
                with torch.no_grad():
                    self.lane_head.bias.copy_(torch.tensor([2.0, 0.0, 0.0]))
            keep = torch.ones(state_dim)
            keep[WHEEL] = 0.0
            self.register_buffer("state_keep", keep, persistent=False)

        def time_embed(self, age):  # age (..., ) seconds -> (..., d)
            a = age[..., None] * self.freqs
            return self.time_proj(torch.cat([a.sin(), a.cos()], dim=-1))

        def forward(self, img, ages, states, command, det=None, lane=None, lane_prev=None):
            """img (B, T, N, 15, feat_dim); ages (B, T) s; states (B, T, 12); command (B, 7 [+ route_dim]);
            det (B, T, N, 15, detail_dim): lamp-colour detail / 255 (``colour_tokens``; models with detail_dim).
            Models with ``lane_shift``: ``lane`` (B,) the recorded decision to steer by (-1: not recorded,
            keep), else its own; ``lane_prev`` (B,) the decision it drove by a step ago (``lane_decision``)."""
            b, t, n, k, _ = img.shape
            dev = img.device
            if self.blind_wheel:
                states = states * self.state_keep
            tok = self.img_proj(img)
            if self.detail_dim:
                tok = tok + self.det_proj(det)
            tok = tok + self.cam_emb(torch.arange(n, device=dev))[None, None, :, None, :]
            tok = tok + self.pos_emb(torch.arange(k, device=dev))[None, None, None, :, :]
            te = self.time_embed(ages)  # (B, T, d)
            tok = tok + te[:, :, None, None, :] + self.type_emb.weight[0]
            st = self.state_proj(states) + te + self.type_emb.weight[1]
            cm = self.cmd_proj(command[:, :self.cmd_dim]) + self.type_emb.weight[2]
            if self.route_dim:
                route = command[:, self.cmd_dim:self.cmd_dim + self.route_dim]
                if route.shape[1] == self.route_dim:  # recordings without the preview: zeros, nothing added
                    cm = cm + self.route_proj(route) * (route.abs().sum(1, keepdim=True) > 0)
            if self.detail_dim:  # the light reader's verdict rides with the route command
                light = self.light(torch.cat([det.flatten(1), states[:, -1, :1]], 1))
                cm = cm + self.light_proj(light.softmax(-1).detach())  # it learns from its label only
            cm = cm[:, None]
            q = self.queries[None].expand(b, -1, -1) + self.type_emb.weight[[3, 3, 4]][None]
            x = torch.cat([tok.reshape(b, t * n * k, -1), st, cm, q], dim=1)
            if self.training and torch.is_grad_enabled():
                # gradient checkpointing: keep only each layer's input and recompute its attention
                # maps in the backward pass (the maps are ~250 tokens squared per head and sample)
                from torch.utils.checkpoint import checkpoint

                for layer in self.encoder.layers:
                    x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = self.encoder(x)
            h = self.norm(x)
            qa, qc, qv = h[:, -3], h[:, -2], h[:, -1]
            out = self.act_head(qa)
            raw = out[:, :3]
            self.last_pedal_logits = raw[:, 1:3]  # for a loss that never saturates (see bc_loss)
            steer = raw[:, 0]
            if self.route_steer:  # a correction to pure pursuit on the route preview
                route = command[:, self.cmd_dim:self.cmd_dim + self.route_dim]
                look = None
                if self.lane_shift:
                    self.last_lane = self.lane_head(qa)
                    if lane is None:
                        lane = lane_decision(self.last_lane, command[:, self.cmd_dim - 1] * 100.0, lane_prev,
                                             self.lane_move, self.lane_beside, states[:, -1, 0] * 15.0,
                                             self.lane_fresh)
                    self.last_lane_k = lane.clamp(min=0)
                    route, look = shift_route(route, self.last_lane_k)
                if self.guide_look is not None:  # a move the route needs: the autopilot's lane-change look-ahead
                    g = guided_look(self.guide_look.to(route))
                    look = g if look is None else torch.maximum(look, g)
                base = route_pursuit(route, states[:, -1, 0] * 15.0, look)
                self.last_pursuit = base
                steer = steer + torch.atanh(base.clamp(-0.995, 0.995))
            mean = torch.stack([torch.tanh(steer), torch.sigmoid(raw[:, 1]), torch.sigmoid(raw[:, 2])], dim=1)
            self.last_speed = self.speed_head(qa).squeeze(-1)  # speed target (see target_output)
            self.last_hold = self.hold_head(qa).squeeze(-1)  # below control.STOP_DOMAIN: stop (> 0) or go
            # logits over N_CONTROL: the light reader's where there is one, else an auxiliary probe
            self.last_ctl = light if self.detail_dim else self.ctl_head(qa)
            ch = self.chunk_head(qc).view(b, HORIZON, 3)
            chunk = torch.stack([torch.tanh(ch[..., 0]), torch.sigmoid(ch[..., 1]), torch.sigmoid(ch[..., 2])], dim=-1)
            return mean, out[:, 3:], chunk, self.value_head(qv).squeeze(-1)

    return DriveFormer()


def target_output(v_ref, speed, target: str = "accel"):
    """What the speed-target output learns from the autopilot's target speed ``v_ref`` (tensors).

    "accel": the acceleration the target asks for, (v_ref - speed) / LOOK. "speed": the target
    speed itself, which is nearly the current speed on almost every step: a model trained on it
    copies its speedometer (it never slows for a red light, and once stopped it stays stopped).
    Where cruise control held the autopilot at standstill the target is 0, what it drove with
    (``control.held``), so the policy learns a clear stop rather than the 0.16 m/s next to the edge
    of the hold band."""
    from .control import LOOK, held

    v_ref = held(v_ref, speed)
    if target == "speed":
        return v_ref / SPEED_SCALE
    return ((v_ref - speed) / LOOK).clamp(-8.0, 2.5) / ACCEL_SCALE


def lane_label(command: np.ndarray, exp_route: np.ndarray) -> np.ndarray:
    """The lane decision the autopilot drove by (labels for ``lane_head``): 0 keep the preview's lane,
    1 one lane left of it, 2 one lane right; -1 where it cannot be told (no preview, no recorded
    path, within ``LANE_MIN_DIST`` of a junction). ``command`` (T, CMD_DIM) as recorded, ``exp_route``
    (T, 14): the path the autopilot steered by, as the preview (``env.expert_action`` "route")."""
    from .env import N_CMD, ROUTE_SCALE

    g = command[:, N_CMD:].reshape(len(command), -1, 2) * ROUTE_SCALE
    e = exp_route.reshape(len(exp_route), -1, 2) * ROUTE_SCALE
    off = (e[:, LANE_NEAR, 1] - g[:, LANE_NEAR, 1]).mean(1)  # m to the left of the preview
    ok = (np.abs(g).sum((1, 2)) > 0) & (np.abs(e).sum((1, 2)) > 0) & (command[:, N_CMD - 1] * 100.0 > LANE_MIN_DIST)
    k = np.where(off > LANE_W / 2, 1, np.where(off < -LANE_W / 2, 2, 0))
    return np.where(ok, k, -1).astype(np.int64)


def lane_decision(logits, dist, prev=None, move=None, beside=None, speed=None, fresh=None):
    """The lane to drive by from ``lane_head`` logits (B, 3): a move needs ``LANE_CONF`` (staying with the
    move it is making, ``prev``, ``LANE_KEEP_CONF``) and ``dist`` (B,) m to the next junction above
    ``LANE_MIN_DIST``; else 0, keep. ``move``: instead, move when P(left) + P(right) reaches it (half of it
    to stay with the move it is making), to the likelier side; a decision that fires earlier.
    ``beside`` (B, 2): 1 where the map has a lane to the left / right of the preview's lane
    (``DrivingEnv.lanes_beside``); a side without one is never chosen. With ``move``, only the sides the
    map has count to start a move (a wish for the missing side, as the model keeps up for a while after a
    move into the outer lane, is no reason to go the other way), but a move under way goes on while
    P(left) + P(right) holds half the threshold (P(left) alone dipped below it on flood route 6:2 and the
    car swerved back beside a fountain). ``speed`` (B,) m/s: with ``move``, a move starts only at
    ``LANE_MIN_SPEED`` or faster. ``fresh`` (B,) bool: with ``move`` and ``beside``, where no move has been
    under way for a while (MAP_SIDE_REST), both sides count to start one, to the side the map has."""
    torch, _ = _torch()
    p = logits.softmax(-1)
    side = torch.ones_like(p[:, 1:]) if beside is None else beside.to(p)
    if move is not None:
        mine = p[:, 1:] * side  # the sides the map has
        conf, k = mine.sum(-1), mine.argmax(-1) + 1
        if fresh is not None:  # rested: any wish to move counts, the map picks where
            conf = torch.where(fresh.to(p.device).bool(), p[:, 1:].sum(-1), conf)
        need = torch.full_like(conf, move)
        start = torch.ones_like(conf, dtype=torch.bool)
        if prev is not None:
            prev = prev.to(k)
            on = (prev > 0) & (side.gather(1, (prev.clamp(min=1) - 1)[:, None])[:, 0] > 0)
            k = torch.where(on, prev, k)
            conf = torch.where(on, p[:, 1:].sum(-1), conf)
            need = torch.where(on, torch.full_like(conf, move / 2), need)
            start = ~on
        if speed is not None:
            need = torch.where(start & (speed < LANE_MIN_SPEED), torch.full_like(conf, 2.0), need)
        there = side.gather(1, (k - 1)[:, None])[:, 0] > 0
        return torch.where(there & (conf >= need) & (dist > LANE_MIN_DIST), k, torch.zeros_like(k))
    p = p * torch.cat([torch.ones_like(p[:, :1]), side], dim=1)
    conf, k = p.max(-1)
    need = torch.full_like(conf, LANE_CONF)
    if prev is not None:
        need = torch.where(k == prev, torch.full_like(conf, LANE_KEEP_CONF), need)
    return torch.where((k > 0) & (conf >= need) & (dist > LANE_MIN_DIST), k, torch.zeros_like(k))


def shift_route(route, k):
    """The route preview (B, 14) moved ``LANE_W`` to the left (k = 1) or right (k = 2) and the look-ahead
    the autopilot changes lanes with (``expert.CHANGE_LOOK``; None where nothing moves)."""
    torch, _ = _torch()
    from .env import ROUTE_SCALE
    from .expert import CHANGE_LOOK

    side = (k == 1).to(route.dtype) - (k == 2).to(route.dtype)
    has = (route.abs().sum(1) > 0).to(route.dtype)
    out = route.clone()
    out[:, 1::2] = out[:, 1::2] + (side * has * LANE_W / ROUTE_SCALE)[:, None]
    look = torch.where(side != 0, torch.full_like(side, CHANGE_LOOK), torch.zeros_like(side))
    return out, look


def guided_look(guided):
    """The look-ahead the autopilot changes lanes with (``expert.CHANGE_LOOK``) where ``guided`` (B,) is 1: the
    route preview runs in the next lane over, a move the route needs (``DrivingEnv`` obs["guided"]), else 0.
    The autopilot makes those moves with that look-ahead too; at a crawl the 5 m of ``route_pursuit`` put
    the wheel at full lock and the car stalled in deep water. Told from the preview's shape instead (its
    start over 1 m to the side) it also fired on the way out of turns and the car ran wide into parked cars."""
    from .expert import CHANGE_LOOK

    return guided * CHANGE_LOOK


def route_pursuit(route, speed, min_look=None):
    """The autopilot's pure-pursuit steering (``ExpertDriver._steer``) on the route preview: ``route``
    (B, 14) as ``env.route_preview`` gives it (points ``ROUTE_AHEAD`` m along the path past the front
    bumper, car frame, / ``ROUTE_SCALE``), ``speed`` (B,) m/s -> steering (B,) in [-1, 1]; 0 where the
    preview is all zeros. Look-ahead 4 + 0.55 v m (5-22) from the rear axle, as the autopilot's, and at
    least ``min_look`` (B,) m where given (its lane changes)."""
    torch, _ = _torch()
    from ..backends.mujoco.vehicle import STEER_MAX, WHEEL_BASE
    from .env import EGO_LENGTH, ROUTE_AHEAD, ROUTE_SCALE

    b = route.shape[0]
    if route.shape[1] < 2 * len(ROUTE_AHEAD):
        return torch.zeros(b, device=route.device)
    pts = route[:, : 2 * len(ROUTE_AHEAD)].reshape(b, -1, 2) * ROUTE_SCALE
    ahead = torch.tensor(ROUTE_AHEAD, device=route.device, dtype=route.dtype)
    ld = (4.0 + 0.55 * speed.abs()).clamp(5.0, 22.0)
    if min_look is not None:
        ld = torch.maximum(ld, min_look.to(ld.dtype)).clamp(max=22.0)
    d = ld - (EGO_LENGTH / 2 + WHEEL_BASE / 2)  # arc past the bumper of the point ld past the rear axle
    i = torch.searchsorted(ahead, d.contiguous()).clamp(1, len(ROUTE_AHEAD) - 1)
    w = ((d - ahead[i - 1]) / (ahead[i] - ahead[i - 1]))[:, None]
    rows = torch.arange(b, device=route.device)
    tgt = pts[rows, i - 1] + w * (pts[rows, i] - pts[rows, i - 1])  # linear between the points
    a0, a1, a2 = (float(x) for x in ROUTE_AHEAD[:3])  # below the first point (slow, tight turns): a parabola
    x = d[:, None]
    quad = (pts[:, 0] * ((x - a1) * (x - a2) / ((a0 - a1) * (a0 - a2))) + pts[:, 1] * ((x - a0) * (x - a2) / ((a1 - a0) * (a1 - a2)))
            + pts[:, 2] * ((x - a0) * (x - a1) / ((a2 - a0) * (a2 - a1))))  # fmt: skip
    tgt = torch.where(x < a0, quad, tgt)
    alpha = torch.atan2(tgt[:, 1], tgt[:, 0] + WHEEL_BASE / 2)
    delta = torch.atan2(2 * WHEEL_BASE * torch.sin(alpha), ld)
    has = (route.abs().sum(1) > 0).to(route.dtype)
    return (delta / STEER_MAX).clamp(-1.0, 1.0) * has


def target_speed(out: float, speed: float, target: str = "accel") -> float:
    """The target speed (m/s) for cruise control from the speed-target output (inverse of ``target_output``)."""
    from .control import LOOK

    if target == "speed":
        return max(out * SPEED_SCALE, 0.0)
    return max(speed + LOOK * out * ACCEL_SCALE, 0.0)


def turn_capped(v_ref: float, command: np.ndarray, cap: float, within: float = 25.0) -> float:
    """The autopilot's rule for turns, from the route command the agent is given (one-hot of
    follow / left / right / straight / U-turn / arrive, then metres to the junction / 100): no
    faster than ``cap`` within ``within`` m of a left, right or U-turn."""
    turn = command[1] + command[2] + command[4] > 0.5
    return min(v_ref, cap) if turn and command[6] * 100.0 < within else v_ref


def load_weights(model, state: dict) -> None:
    """Load a checkpoint, which may predate the target-speed head (that head then starts untrained)."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith(NEW_PARTS) for k in missing), (missing, unexpected)


class PCA:
    """Fixed linear compression of backbone features (fitted on training data, stored in checkpoints)."""

    def __init__(self, mean: np.ndarray, comp: np.ndarray) -> None:
        self.mean = np.asarray(mean, np.float32)
        self.comp = np.asarray(comp, np.float32)  # (k, 512)

    @classmethod
    def fit(cls, x: np.ndarray, k: int) -> PCA:
        """Top-``k`` principal directions of rows ``x`` (n, 512), via the 512 x 512 covariance."""
        x = np.asarray(x, np.float64)
        mean = x.mean(0)
        xc = x - mean
        evals, evecs = np.linalg.eigh(xc.T @ xc)  # ascending
        evals, evecs = evals[::-1].clip(min=0.0), evecs[:, ::-1]
        pca = cls(mean, evecs[:, :k].T)
        pca.explained = float(evals[:k].sum() / max(evals.sum(), 1e-12))
        return pca

    def __call__(self, x):
        """numpy or torch array (..., 512) -> (..., k)."""
        if isinstance(x, np.ndarray):
            return (x.astype(np.float32) - self.mean) @ self.comp.T
        torch, _ = _torch()
        m = torch.as_tensor(self.mean, device=x.device)
        c = torch.as_tensor(self.comp, device=x.device)
        return (x.float() - m) @ c.T


def chunk_loss(chunk, target, mask):
    """L1 over the future controls that exist (mask (B, H) = 1 inside the episode)."""
    err = (chunk - target).abs().sum(-1)
    return (err * mask).sum() / mask.sum().clamp(min=1.0)


class TransformerRunner:
    """Callable policy for the env with its own frame history (call ``reset()`` per episode)."""

    def __init__(self, model, encoder: SpatialEncoder, pca: PCA | None = None, jpeg: bool = True,
                 one_pedal: bool = True, speed: str | None = None, turn_cap: float = 0.0,
                 hold: float | None = None, stop_head: bool = False,
                 stop_sign_wait: float | None = None, road_rules: bool = True,
                 unfreeze_wait: float | None = None, lane_move: float | None = None,
                 lane_map: bool = True, guide_look: bool = False, junction_wait: float = 0.0,
                 creep: bool = False, map_side: float | None = None) -> None:  # fmt: skip
        from .control import (
            CREEP,
            HOLD,
            STANDSTILL,
            STOP_SIGN_WAIT,
            UNFREEZE_WAIT,
            FullStop,
            SpeedDriver,
            StopSign,
            Unfreeze,
        )

        self.model = model.to(encoder.dev).eval()
        self.model.lane_move = lane_move  # models with lane_shift: see lane_decision
        self.guide_look = guide_look  # models with route_steer: see guided_look
        self.lane_map = lane_map  # never move to a side where the map has no lane (obs["lanes"])
        self.map_side = map_side  # s without a move after which any wish to move counts (lane_decision ``fresh``)
        self.enc = encoder
        self.pca = pca
        self.jpeg = jpeg  # training frames were JPEG-compressed; match that at run time
        self.one_pedal = one_pedal  # keep only the larger pedal (policy.pick_one_pedal)
        self.speed = speed  # "accel" / "speed": drive with the speed target through cruise control (control.py)
        self.turn_cap = turn_cap  # m/s: hand-written cap on the target speed near a turn (0 = off; see turn_capped)
        self.hold = HOLD if hold is None else hold  # m/s: cruise control's hold band (control.POLICY_HOLD)
        self.stop_head = stop_head  # slow or stopped, the yes/no stop output decides (control.STOP_DOMAIN)
        self.cruise = SpeedDriver(DT, self.hold)
        self.stop_sign = StopSign(DT, (STOP_SIGN_WAIT if stop_sign_wait is None else stop_sign_wait) * road_rules)
        self.full_stop = FullStop() if road_rules else None  # with the stop output: full stops at signs, arrival
        self.unfreeze = Unfreeze(DT, (UNFREEZE_WAIT if unfreeze_wait is None else unfreeze_wait) * road_rules,
                                 junction_wait * road_rules, CREEP if creep else STANDSTILL)
        self.reset()

    def reset(self) -> None:
        self.frames: list = []
        self.states: list = []
        self.details: list = []
        self.cruise.reset()
        self.stop_sign.reset()
        if self.full_stop is not None:
            self.full_stop.reset()
        self.unfreeze.reset()
        self.v_ref = 0.0
        self.lane_prev = 0  # the lane decision of the last step (models with lane_shift)
        self.prev_route = None
        self.rested = float("inf")  # s since a move was last under way

    def _lane_prev(self, command, torch, dev):
        """The move the car is making, for ``lane_decision``; none once the preview jumped toward it
        (the tracker put the car in the new lane: the preview now runs where it was heading)."""
        from .env import N_CMD, ROUTE_SCALE

        y = float(np.mean(command[N_CMD:][1::2][list(LANE_NEAR)])) * ROUTE_SCALE
        if self.prev_route is not None and self.lane_prev:
            side = 1.0 if self.lane_prev == 1 else -1.0
            if (y - self.prev_route) * side > LANE_W / 2:
                self.lane_prev = 0
        self.prev_route = y
        return torch.tensor([self.lane_prev], device=dev)

    def __call__(self, obs: dict) -> dict:
        torch, _ = _torch()
        dev = self.enc.dev
        from .jpeg import roundtrip

        images = roundtrip(obs["images"]) if self.jpeg else obs["images"]
        f = self.enc(images[None])[0]  # (N, 15, 512)
        if self.model.detail_dim:  # from the raw frames, as collect records them
            self.details.append(torch.as_tensor(colour_tokens(obs["images"]), device=dev).float() / 255.0)
        self.frames.append(self.pca(f) if self.pca is not None else f)
        self.states.append(torch.as_tensor(obs["state"], device=dev))
        t = len(self.frames) - 1
        idx, ages = history_index(t)
        img = torch.stack([self.frames[i] for i in idx])[None]
        st = torch.stack([self.states[i] for i in idx])[None]
        cm = torch.as_tensor(obs["command"][None], device=dev)
        det = torch.stack([self.details[i] for i in idx])[None] if self.model.detail_dim else None
        lane_prev = self._lane_prev(obs["command"], torch, dev) if getattr(self.model, "lane_shift", False) else None
        beside = obs.get("lanes") if self.lane_map else None
        self.model.lane_beside = None if beside is None else torch.as_tensor(beside[None], device=dev)
        fresh = self.map_side is not None and beside is not None and self.rested >= self.map_side - 1e-6
        self.model.lane_fresh = torch.tensor([fresh], device=dev) if self.map_side is not None else None
        guided = obs.get("guided") if self.guide_look else None
        self.model.guide_look = None if guided is None else torch.as_tensor(guided, device=dev).float().reshape(1)
        with torch.no_grad():
            mean, gl, _, _ = self.model(img, torch.as_tensor(ages[None], dtype=torch.float32, device=dev), st, cm, det,
                                        lane_prev=lane_prev)
        if lane_prev is not None:
            self.lane_prev = int(self.model.last_lane_k[0])
            self.rested = 0.0 if self.lane_prev else self.rested + DT
        keep = HIST * STRIDE + 1
        if len(self.frames) > keep:  # only the history window is needed
            drop = len(self.frames) - keep
            self.frames, self.states, self.details = self.frames[drop:], self.states[drop:], self.details[drop:]
        from .policy import pick_one_pedal

        ctl = mean[0].cpu().numpy().astype(np.float32)
        if self.speed:
            from .control import HOLD_SPEED, POLICY_GO, STOP_DOMAIN, UNFREEZE_GO
            from .env import N_CMD

            v = float(obs["state"][0]) * 15.0
            self.v_ref = target_speed(float(self.model.last_speed[0]), v, self.speed)
            if self.stop_head:
                p_ctl = self.model.last_ctl[0].softmax(-1)
                sign = float(p_ctl[N_CONTROL - 1])  # the reader: a stop sign ahead
                stop = self.stop_sign(float(self.model.last_hold[0]) > 0.0, v, sign)
                stop = self.unfreeze(stop, v, float(p_ctl[2:].sum()), float(obs["command"][N_CMD - 1]) * 100.0)
                if v < STOP_DOMAIN:
                    if stop:
                        self.v_ref = 0.0
                    elif self.unfreeze.release > 0.0:
                        self.v_ref = max(self.v_ref, UNFREEZE_GO)
                    elif v < HOLD_SPEED:
                        self.v_ref = max(self.v_ref, POLICY_GO)
                if self.full_stop is not None and self.full_stop(v, obs["command"], sign):
                    self.v_ref = 0.0
            if self.turn_cap:
                self.v_ref = turn_capped(self.v_ref, obs["command"], self.turn_cap)
            throttle, brake, gear = self.cruise(self.v_ref, obs["state"])
            return {"control": np.array([ctl[0], throttle, brake], np.float32), "gear": gear}
        return {"control": pick_one_pedal(ctl) if self.one_pedal else ctl, "gear": int(gl[0].argmax().item())}
