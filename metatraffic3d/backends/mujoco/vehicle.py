"""The ego car: a MuJoCo multibody car driven by direct controls.

Action (what an end-to-end policy outputs):
    steer    in [-1, 1]  road-wheel angle target (full lock = 0.6 rad), rate-limited
    throttle in [0, 1]   engine torque request
    brake    in [0, 1]   brake torque on all four wheels, with anti-lock (ABS)
    gear     in {R, N, 1, 2, 3, 4, 5}  (index 0..6); shifting takes 0.35 s with no drive torque

Physics: free chassis (1300 kg) on four sprung wheels with tyre contacts (friction set by the
weather), steerable front knuckles, rear-wheel drive. Each wheel rides on a spring and damper
(1.7 Hz, 10 cm of travel each way): a rigid car on four points is held up by three of them
wherever the ground twists, so on hilly streets one tyre carried no load most of the time and
traction, braking and hill starts depended on which one it was. Engine torque follows a torque curve
of engine speed, which follows the driven wheels through the gear and final drive ratios;
below idle the clutch slips. Gravity, slopes and friction come from MuJoCo.

Standing water (``water_depth``) drags on the tyres and, once deeper than the ground
clearance, on the body; ``engine_dead`` (water in the air intake) cuts the drive torque; ``push``
is an external force on the chassis (a manhole fountain). MuJoCo takes the larger of two
friction coefficients in contact, so ``set_friction`` sets the tyres and the road geoms together
(only the ego touches the road; contact stiffness stays the default mix of the two).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

GEARS = ("R", "N", "1", "2", "3", "4", "5")
RATIOS = {"R": -3.3, "N": 0.0, "1": 3.6, "2": 2.15, "3": 1.45, "4": 1.08, "5": 0.84}
FINAL_DRIVE = 3.9
WHEEL_R = 0.33
WHEEL_BASE = 2.75
TRACK = 1.58
IDLE_RPM, PEAK_RPM, REDLINE = 850.0, 4200.0, 6600.0
PEAK_TORQUE = 330.0  # N m
BRAKE_TORQUE = 2600.0  # N m per wheel at full brake
STEER_MAX = 0.6
STEER_RATE = 0.9  # rad/s
TC_SLIP = 0.5  # m/s: a driven wheel turning this much faster than the ground under it is spinning
TC_GAIN = 400.0  # N m of traction-control brake per m/s of spin beyond TC_SLIP
ABS_SLIP = 0.15  # a braked wheel may turn this share slower than the ground under it before the ABS lets off
ABS_BAND = 0.15  # ... and lets off fully at ABS_SLIP + ABS_BAND (a wheel about to lock)
SHIFT_TIME = 0.35
BODY_MASS = 1231.0  # kg: the sprung chassis and cabin
SUSP_K = 35000.0  # N/m per wheel: about 1.7 Hz with a quarter of the body on each spring
SUSP_C = 2300.0  # N s/m per wheel: about a third of critical damping
SUSP_TRAVEL = 0.10  # m of bump and rebound from the static ride height
GROUND_CLEARANCE = 0.15  # m: deeper water pushes on the body, not just the tyres
WATER_CD = 0.5  # drag coefficient of the wetted frontal area
HULL_FILL = 0.65  # share of the body below the waterline that displaces water (cars are not watertight)
HULL_AREA = 4.4 * 1.76  # m^2: footprint of the body (the chassis box)
FRICTION = {"clear": 1.0, "overcast": 1.0, "dusk": 1.0, "night": 0.95, "rain": 0.65, "fog": 0.85, "snow": 0.35}


def engine_torque(rpm: float) -> float:
    """Full-throttle torque curve (N m)."""
    if rpm < IDLE_RPM:
        return PEAK_TORQUE * 0.55
    if rpm < PEAK_RPM:
        return PEAK_TORQUE * (0.55 + 0.45 * (rpm - IDLE_RPM) / (PEAK_RPM - IDLE_RPM))
    if rpm < REDLINE:
        return PEAK_TORQUE * (1.0 - 0.35 * (rpm - PEAK_RPM) / (REDLINE - PEAK_RPM))
    return 0.0  # rev limiter


def ego_xml(prefix: str = "ego", parts_xml: str = "", cameras_xml: str = "", lights_xml: str = "") -> str:
    """MJCF body for the ego car (chassis collides with traffic; wheels with the ground)."""
    # preloaded so that the static ride height is the design one (joint at 0 under the body's weight)
    susp = (f'<joint name="{{}}" type="slide" axis="0 0 1" stiffness="{SUSP_K:.0f}" '
            f'springref="{-BODY_MASS * 9.81 / 4 / SUSP_K:.4f}" damping="{SUSP_C:.0f}" limited="true" '
            f'range="{-SUSP_TRAVEL} {SUSP_TRAVEL}" armature="0.01"/>')  # fmt: skip
    wheels = []
    for name, x, y, steer in (("fl", WHEEL_BASE / 2, TRACK / 2, True), ("fr", WHEEL_BASE / 2, -TRACK / 2, True),
                              ("rl", -WHEEL_BASE / 2, TRACK / 2, False), ("rr", -WHEEL_BASE / 2, -TRACK / 2, False)):  # fmt: skip
        wheel = (f'<body name="{prefix}_{name}" pos="{0 if steer else x} {0 if steer else y} {0 if steer else WHEEL_R}">'
                 f'{"" if steer else susp.format(f"{prefix}_{name}_susp")}'
                 f'<joint name="{prefix}_{name}_spin" type="hinge" axis="0 1 0" damping="0.05" armature="0.6"/>'
                 f'<geom name="{prefix}_{name}_tyre" type="cylinder" size="{WHEEL_R} 0.11" euler="1.5708 0 0" mass="20" '
                 f'rgba="0.08 0.08 0.09 1" friction="1.0 0.01 0.0005" condim="6" contype="1" conaffinity="1" group="2" '
                 f'solref="0.004 1" solimp="0.95 0.99 0.001"/></body>')  # fmt: skip
        if steer:
            wheels.append(f'<body name="{prefix}_{name}_knuckle" pos="{x} {y} {WHEEL_R}">{susp.format(f"{prefix}_{name}_susp")}'
                          f'<joint name="{prefix}_{name}_steer" type="hinge" axis="0 0 1" range="-0.65 0.65" damping="20" armature="0.5"/>'
                          f'<geom type="sphere" size="0.06" mass="8" contype="0" conaffinity="0" group="3"/>{wheel}</body>')  # fmt: skip
        else:
            wheels.append(wheel)
    return (f'<body name="{prefix}" pos="0 0 0.6"><freejoint name="{prefix}_root"/>'
            f'<geom name="{prefix}_chassis" type="box" size="2.2 0.88 0.32" pos="0 0 0.72" mass="{BODY_MASS - 1:.0f}" '
            f'rgba="0 0 0 0" contype="2" conaffinity="2" group="3"/>'
            f'<geom name="{prefix}_cabin" type="box" size="1.2 0.8 0.3" pos="-0.2 0 1.25" mass="1" '
            f'rgba="0 0 0 0" contype="2" conaffinity="2" group="3"/>'
            f'<site name="{prefix}_imu" pos="0 0 0.7"/>{parts_xml}{cameras_xml}{lights_xml}{"".join(wheels)}</body>')


def ego_actuators(prefix: str = "ego") -> str:
    acts = [f'<position name="{prefix}_{w}_steer" joint="{prefix}_{w}_steer" kp="9000" kv="300" ctrlrange="-0.65 0.65"/>'
            for w in ("fl", "fr")]  # fmt: skip
    for w in ("fl", "fr", "rl", "rr"):
        acts.append(f'<motor name="{prefix}_{w}_torque" joint="{prefix}_{w}_spin" ctrlrange="-12000 12000"/>')
    return "".join(acts)


@dataclass
class EgoState:
    speed: float  # m/s along the car (negative when reversing)
    rpm: float
    gear: str
    steer: float  # current road-wheel angle, rad
    shifting: bool
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    roll: float
    yaw_rate: float
    accel: float  # longitudinal, m/s^2


class EgoCar:
    """Turns direct controls into actuator torques every physics step."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str = "ego") -> None:
        self.m, self.d = model, data
        self.body = model.body(prefix).id
        self.root_qpos = model.jnt_qposadr[model.joint(f"{prefix}_root").id]
        self.root_dof = model.jnt_dofadr[model.joint(f"{prefix}_root").id]
        self.steer_act = [model.actuator(f"{prefix}_{w}_steer").id for w in ("fl", "fr")]
        self.torque_act = {w: model.actuator(f"{prefix}_{w}_torque").id for w in ("fl", "fr", "rl", "rr")}
        self.spin_dof = {w: model.jnt_dofadr[model.joint(f"{prefix}_{w}_spin").id] for w in ("fl", "fr", "rl", "rr")}
        self.steer_qpos = [model.jnt_qposadr[model.joint(f"{prefix}_{w}_steer").id] for w in ("fl", "fr")]
        self.susp_qpos = [model.jnt_qposadr[model.joint(f"{prefix}_{w}_susp").id] for w in ("fl", "fr", "rl", "rr")]
        self.susp_dof = [model.jnt_dofadr[model.joint(f"{prefix}_{w}_susp").id] for w in ("fl", "fr", "rl", "rr")]
        self.tyres = [model.geom(f"{prefix}_{w}_tyre").id for w in ("fl", "fr", "rl", "rr")]
        self.chassis = [model.geom(f"{prefix}_chassis").id, model.geom(f"{prefix}_cabin").id]
        self.reset_controls()
        self._last_v = 0.0

    def reset_controls(self) -> None:
        self.gear = "1"
        self.target_gear = "1"
        self.shift_timer = 0.0
        self.steer_cmd = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self.steer_angle = 0.0
        self.water_depth = 0.0
        self.ground_z = 0.0  # ground height under the car (the water stands on it)
        self.engine_dead = False
        self.push = np.zeros(6)  # external force and torque on the chassis (world frame)
        if hasattr(self, "d"):
            self.d.xfrc_applied[self.body] = 0.0

    def place(self, x: float, y: float, z: float, yaw: float, speed: float = 0.0, pitch: float = 0.0,
              roll: float = 0.0) -> None:  # fmt: skip
        """Put the car at a pose; ``pitch``/``roll`` should match the ground slope (pitch + = nose down)."""
        q = self.root_qpos
        self.d.qpos[q:q + 3] = (x, y, z + 0.12)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        self.d.qpos[q + 3:q + 7] = (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                                    cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)  # fmt: skip
        dof = self.root_dof
        self.d.qvel[dof:dof + 6] = 0.0
        self.d.qvel[dof] = speed * math.cos(yaw)
        self.d.qvel[dof + 1] = speed * math.sin(yaw)
        for _w, i in self.spin_dof.items():
            self.d.qvel[i] = speed / WHEEL_R
        for q in self.steer_qpos:
            self.d.qpos[q] = 0.0
        for q, i in zip(self.susp_qpos, self.susp_dof):  # static ride height
            self.d.qpos[q] = 0.0
            self.d.qvel[i] = 0.0
        self.reset_controls()
        self._last_v = speed

    def set_friction(self, mu: float, road=()) -> None:
        """Grip of the tyres on the road: set on the tyres and on the road geoms ``road``."""
        for g in (*self.tyres, *road):
            self.m.geom_friction[g, 0] = mu

    def act(self, steer: float, throttle: float, brake: float, gear: int | str) -> None:
        self.steer_cmd = float(np.clip(steer, -1, 1))
        self.throttle = float(np.clip(throttle, 0, 1))
        self.brake = float(np.clip(brake, 0, 1))
        g = GEARS[int(gear)] if not isinstance(gear, str) else gear
        if g != self.target_gear:
            self.target_gear = g
            self.shift_timer = SHIFT_TIME

    # ---------------------------------------------------------------- per physics step
    def apply(self, dt: float) -> None:
        d = self.d
        if self.shift_timer > 0:
            self.shift_timer -= dt
            if self.shift_timer <= 0:
                self.gear = self.target_gear
        # steering (rate limited), with a little Ackermann
        target = self.steer_cmd * STEER_MAX
        step = STEER_RATE * dt
        self.steer_angle += float(np.clip(target - self.steer_angle, -step, step))
        a = self.steer_angle
        if abs(a) > 1e-4:
            r = WHEEL_BASE / math.tan(abs(a))
            inner = math.atan(WHEEL_BASE / max(r - TRACK / 2, 0.5))
            outer = math.atan(WHEEL_BASE / (r + TRACK / 2))
            left, right = (inner, outer) if a > 0 else (-outer, -inner)
        else:
            left = right = 0.0
        d.ctrl[self.steer_act[0]] = left
        d.ctrl[self.steer_act[1]] = right
        # drivetrain (rear-wheel drive)
        omega = {w: d.qvel[i] for w, i in self.spin_dof.items()}
        w_drive = (omega["rl"] + omega["rr"]) / 2
        ratio = 0.0 if self.shift_timer > 0 else RATIOS[self.gear]
        rpm = abs(w_drive * ratio * FINAL_DRIVE) * 60 / (2 * math.pi)
        self.rpm = max(rpm, IDLE_RPM)
        drive = 0.0
        if ratio != 0.0 and not self.engine_dead:
            t_engine = self.throttle * engine_torque(rpm)
            t_engine -= (1 - self.throttle) * 25.0 * min(rpm / 3000.0, 1.0)  # engine braking
            drive = t_engine * ratio * FINAL_DRIVE * 0.9
        tc = self._traction_control(omega, drive) if drive != 0.0 else {}
        keep = self._anti_lock(omega) if self.brake > 0.0 else {}
        for w in ("fl", "fr", "rl", "rr"):
            brake = -self.brake * BRAKE_TORQUE * math.tanh(omega[w] / 0.5) * keep.get(w, 1.0)
            torque = brake + (drive / 2 - tc.get(w, 0.0) if w in ("rl", "rr") else 0.0)
            d.ctrl[self.torque_act[w]] = torque
        # standing water and external pushes
        f = self.push.copy()
        if self.water_depth > 0.0:
            dof = self.root_dof
            vx, vy = d.qvel[dof], d.qvel[dof + 1]
            sp = math.hypot(vx, vy)
            h = min(self.water_depth, 0.6)
            area = 4 * 0.2 * h + 2 * TRACK * max(h - GROUND_CLEARANCE, 0.0)  # tyres, then the body
            k = 0.5 * 1000.0 * WATER_CD * area * sp
            f[0] -= k * vx
            f[1] -= k * vy
            # buoyancy: water above the underbody lifts the car and unloads the tyres (a foot of
            # water takes ~55 % of the weight off them; at ~0.4 m it floats). The body origin rests
            # on the ground, so the underbody is GROUND_CLEARANCE above it: a lifted car displaces
            # less and settles where buoyancy equals weight; the water damps its heave.
            vz = d.qvel[dof + 2]
            sub = float(np.clip(self.ground_z + self.water_depth - d.qpos[self.root_qpos + 2] - GROUND_CLEARANCE, 0.0, 0.6))
            if sub > 0.0:
                f[2] += 1000.0 * 9.81 * HULL_FILL * HULL_AREA * sub - 0.5 * 1000.0 * HULL_AREA * abs(vz) * vz
        d.xfrc_applied[self.body] = f

    def _anti_lock(self, omega: dict) -> dict:
        """Share of the brake torque each wheel keeps: the ABS of any modern car lets off a wheel that
        is about to lock, so the tyre keeps rolling and the car still steers while braking hard.

        Full brake (2600 N m a wheel) is about three times what the tyres can put on a dry road: without
        it a hard stop locked all four wheels, even at 40 % brake in the rain, and a sliding car goes
        straight on whatever the wheel says (and turns on a cambered street) into whatever is there."""
        d, dof = self.d, self.root_dof
        fx, fy = d.xmat[self.body][0], d.xmat[self.body][3]  # heading (body x axis) in the world
        v = d.qvel[dof] * fx + d.qvel[dof + 1] * fy
        yaw_rate = d.qvel[dof + 5]
        out = {}
        for w, side in (("fl", 1.0), ("fr", -1.0), ("rl", 1.0), ("rr", -1.0)):
            ground = v - yaw_rate * side * TRACK / 2  # speed of the ground under the wheel
            if abs(ground) > 1.0:
                slip = 1.0 - omega[w] * WHEEL_R / ground  # 0 rolling, 1 locked
                out[w] = float(np.clip(1.0 - (slip - ABS_SLIP) / ABS_BAND, 0.0, 1.0))
        return out

    def _traction_control(self, omega: dict, drive: float) -> dict:
        """Brake a driven wheel that spins, as the traction control of any modern car does.

        The rear wheels share the drive like an open differential. A rear wheel that has lost most
        of its load (twisted ground beyond the suspension travel, a crest, a kerb) spins up, takes
        the engine to the rev limiter and leaves the car stalled (or rolling back) on a wet hill.
        Braking the spinning wheel keeps the engine in its working range, so the wheel with grip
        keeps its half of the drive."""
        d, dof = self.d, self.root_dof
        fx, fy = d.xmat[self.body][0], d.xmat[self.body][3]  # heading (body x axis) in the world
        v = d.qvel[dof] * fx + d.qvel[dof + 1] * fy
        yaw_rate = d.qvel[dof + 5]
        sign = 1.0 if drive > 0 else -1.0
        out = {}
        for w, side in (("rl", 1.0), ("rr", -1.0)):
            ground = v - yaw_rate * side * TRACK / 2  # speed of the ground under the wheel
            spin = sign * (omega[w] * WHEEL_R - ground) - TC_SLIP
            if spin > 0.0:
                out[w] = sign * min(TC_GAIN * spin, abs(drive) / 2)
        return out

    # ---------------------------------------------------------------- state
    def state(self, dt: float = 0.05) -> EgoState:
        d = self.d
        q = self.root_qpos
        x, y, z = d.qpos[q:q + 3]
        qw, qx, qy, qz = d.qpos[q + 3:q + 7]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (qw * qy - qz * qx))))
        roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
        dof = self.root_dof
        vx, vy = d.qvel[dof], d.qvel[dof + 1]
        speed = vx * math.cos(yaw) + vy * math.sin(yaw)
        acc = (speed - self._last_v) / max(dt, 1e-3)
        self._last_v = speed
        return EgoState(float(speed), float(getattr(self, "rpm", IDLE_RPM)), self.gear, float(self.steer_angle),
                        self.shift_timer > 0, float(x), float(y), float(z), float(yaw), float(pitch), float(roll),
                        float(d.qvel[dof + 5]), float(acc))  # fmt: skip

    def collisions(self) -> list[int]:
        """Geom ids the chassis is touching (traffic, pedestrians, props)."""
        out = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in self.chassis:
                out.append(int(c.geom2))
            elif c.geom2 in self.chassis:
                out.append(int(c.geom1))
        return out


def auto_gear(gear: str, speed: float, throttle: float) -> str:
    """Simple automatic shift schedule used by the expert driver (upshift ~2500-3000 rpm)."""
    if speed < -0.1 or gear == "R":
        return gear
    up = {"1": 5.5, "2": 10.0, "3": 15.5, "4": 22.0}
    down = {"2": 3.5, "3": 7.5, "4": 12.0, "5": 17.5}
    if gear in up and speed > up[gear] * (0.8 + 0.4 * throttle):
        return str(int(gear) + 1)
    if gear in down and speed < down[gear]:
        return str(int(gear) - 1)
    if gear == "N":
        return "1"
    return gear
