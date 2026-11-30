import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from metatraffic3d.backends.mujoco.vehicle import EgoCar, auto_gear, ego_actuators, ego_xml  # noqa: E402


def _run(seconds, policy, slope=0.0, speed=0.0):
    ground = '<geom type="plane" size="500 500 1" contype="1" conaffinity="1"/>'
    if slope:
        ground = f'<geom type="plane" size="500 500 1" contype="1" conaffinity="1" euler="0 {-math.atan(slope)} 0"/>'
    xml = (f'<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>'
           f'<worldbody>{ground}{ego_xml()}</worldbody><actuator>{ego_actuators()}</actuator></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    car = EgoCar(m, d)
    car.place(0, 0, 0.1, 0.0, speed)
    gear = "1"
    for i in range(int(seconds / 0.002)):
        if i % 25 == 0:
            st = car.state(0.05)
            steer, thr, brk, gear = policy(st, gear)
            car.act(steer, thr, brk, gear)
        car.apply(0.002)
        mujoco.mj_step(m, d)
    return car.state(0.05)


def test_accelerates_and_shifts_up():
    st = _run(6, lambda s, g: (0.0, 1.0, 0.0, auto_gear(s.gear, s.speed, 1.0)))
    assert st.speed > 12.0 and st.gear in ("3", "4")


def test_brakes_to_a_stop():
    st = _run(4, lambda s, g: (0.0, 0.0, 1.0, "2"), speed=14.0)
    assert abs(st.speed) < 0.3


def test_gravity_slows_it_uphill():
    flat = _run(5, lambda s, g: (0.0, 0.5, 0.0, auto_gear(s.gear, s.speed, 0.5)))
    hill = _run(5, lambda s, g: (0.0, 0.5, 0.0, auto_gear(s.gear, s.speed, 0.5)), slope=0.12)
    assert hill.speed < flat.speed - 2.0


def _coast(depth=0.0, speed=14.0, mu=None, brake=0.0, dead=False, throttle=0.0, seconds=4.0):
    xml = (f'<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>'
           f'<worldbody><geom type="plane" size="500 500 1" contype="1" conaffinity="1"/>{ego_xml()}</worldbody>'
           f'<actuator>{ego_actuators()}</actuator></mujoco>')  # fmt: skip
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    car = EgoCar(m, d)
    car.place(0, 0, 0.1, 0.0, speed)
    if mu is not None:
        car.set_friction(mu, road=[0])  # the plane
    car.water_depth, car.engine_dead = depth, dead
    car.act(0.0, throttle, brake, "1" if throttle else "3")
    for _ in range(int(seconds / 0.002)):
        car.apply(0.002)
        mujoco.mj_step(m, d)
    return car.state(0.05)


def test_standing_water_drags_and_deep_water_more():
    dry, shallow, deep = _coast(), _coast(depth=0.06), _coast(depth=0.3)
    assert dry.speed > shallow.speed > deep.speed
    assert deep.speed < 3.0


def test_tyre_grip_follows_set_friction():
    # MuJoCo uses the larger friction of the two geoms: set_friction sets tyres and road together
    dry, wet = _coast(brake=1.0, mu=1.0), _coast(brake=1.0, mu=0.65)
    assert abs(dry.speed) < 0.3 and abs(wet.speed) < 0.3
    assert wet.x > dry.x + 2.0


def test_drowned_engine_gives_no_drive():
    st = _coast(speed=0.0, throttle=1.0, dead=True, seconds=2.0)
    assert abs(st.speed) < 0.2


def _tyre_load(depth: float, seconds: float = 3.0):
    """Total tyre contact force (N) and body height after standing in water of ``depth``."""
    xml = (f'<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>'
           f'<worldbody><geom type="plane" size="500 500 1" contype="1" conaffinity="1"/>{ego_xml()}</worldbody>'
           f'<actuator>{ego_actuators()}</actuator></mujoco>')  # fmt: skip
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    car = EgoCar(m, d)
    car.place(0, 0, 0.0, 0.0, 0.0)
    car.water_depth = depth
    car.act(0.0, 0.0, 1.0, "1")
    for _ in range(int(seconds / 0.002)):
        car.apply(0.002)
        mujoco.mj_step(m, d)
    f6, load = np.zeros(6), 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if {c.geom1, c.geom2} & set(car.tyres):
            mujoco.mj_contactForce(m, d, i, f6)
            load += f6[0]
    return load, float(d.qpos[car.root_qpos + 2]), m.body_subtreemass[car.body] * 9.81


def test_water_above_the_underbody_unloads_the_tyres_and_a_car_floats_without_flying_off():
    dry, z_dry, weight = _tyre_load(0.0)
    wet, _, _ = _tyre_load(0.3)
    assert dry == pytest.approx(weight, rel=0.03)
    assert 0.3 * weight < wet < 0.6 * weight  # a foot of water takes about half the weight off
    afloat, z, _ = _tyre_load(0.6)
    assert afloat < 0.05 * weight and 0.1 < z - z_dry < 0.3  # lifted to where buoyancy = weight, no further


def _hill_start(twist: float, traction_control: bool = True, seconds: float = 6.0, loads: list | None = None):
    """Pull away at a third of the throttle up a wet 7% hill whose surface twists (z = twist * x * y).
    ``loads`` receives each tyre's share of a quarter of the car's weight after settling."""
    n, half = 81, 20.0
    xs = np.linspace(-half, half, n)
    gx, gy = np.meshgrid(xs, xs)  # rows run along y
    z = 0.07 * (gx + half) + twist * gx * gy
    z -= z.min()
    top = z.max() + 1e-3
    elevation = " ".join(f"{v / top:.5f}" for v in z.ravel())
    xml = (f'<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>'
           f'<asset><hfield name="hill" nrow="{n}" ncol="{n}" size="{half} {half} {top:.3f} 1" elevation="{elevation}"/></asset>'
           f'<worldbody><geom type="hfield" hfield="hill" contype="1" conaffinity="1"/>{ego_xml()}</worldbody>'
           f'<actuator>{ego_actuators()}</actuator></mujoco>')  # fmt: skip
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    car = EgoCar(m, d)
    car.place(0, 0, float(z[n // 2, n // 2]) + 0.05, 0.0, 0.0, pitch=-math.atan(0.07))
    car.set_friction(0.65, road=[0])
    if not traction_control:
        car._traction_control = lambda omega, drive: {}
    car.act(0.0, 0.0, 1.0, "1")
    for _ in range(1000):  # settle with the brakes on
        car.apply(0.002)
        mujoco.mj_step(m, d)
    if loads is not None:
        f6, quarter = np.zeros(6), m.body_subtreemass[car.body] * 9.81 / 4
        for t in car.tyres:
            load = 0.0
            for i in range(d.ncon):
                if t in (d.contact[i].geom1, d.contact[i].geom2):
                    mujoco.mj_contactForce(m, d, i, f6)
                    load += f6[0]
            loads.append(load / quarter)
    car.act(0.0, 0.3, 0.0, "1")
    for _ in range(int(seconds / 0.002)):
        car.apply(0.002)
        mujoco.mj_step(m, d)
    return car.state(0.05)


def test_sprung_wheels_keep_all_four_tyres_on_twisted_ground_and_pull_away_up_a_wet_hill():
    # a rigid car on four points rests on three of them where the ground twists: one rear wheel
    # carried nothing, spun, and the car rolled back down a wet hill at this throttle
    loads: list = []
    assert _hill_start(0.0).speed > 3.0
    assert _hill_start(0.01, loads=loads).speed > 3.0
    assert min(loads) > 0.5, loads
    assert _hill_start(0.01, traction_control=False).speed > 3.0


def test_traction_control_brakes_a_spinning_driven_wheel():
    xml = (f'<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>'
           f'<worldbody><geom type="plane" size="500 500 1" contype="1" conaffinity="1"/>{ego_xml()}</worldbody>'
           f'<actuator>{ego_actuators()}</actuator></mujoco>')  # fmt: skip
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    car = EgoCar(m, d)
    car.place(0, 0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(m, d)
    omega = {"fl": 0.0, "fr": 0.0, "rl": 3.0 / 0.33, "rr": 0.0}  # the left rear wheel spins at 3 m/s
    tc = car._traction_control(omega, 2000.0)
    assert set(tc) == {"rl"} and 0.0 < tc["rl"] <= 1000.0


def test_anti_lock_brakes_keep_the_wheels_turning_and_the_car_steering():
    # full brake from 10 m/s in the rain: the wheels keep rolling and a turned wheel still turns the car
    xml = (f'<mujoco><compiler angle="radian"/><option timestep="0.002" integrator="implicitfast"/>'
           f'<worldbody><geom type="plane" size="500 500 1" contype="1" conaffinity="1"/>{ego_xml()}</worldbody>'
           f'<actuator>{ego_actuators()}</actuator></mujoco>')  # fmt: skip
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    car = EgoCar(m, d)
    car.place(0, 0, 0.1, 0.0, 10.0)
    car.set_friction(0.65, road=[0])
    car.act(0.3, 0.0, 1.0, "3")
    for _ in range(250):
        car.apply(0.002)
        mujoco.mj_step(m, d)
    st = car.state(0.05)
    wheels = [d.qvel[i] * 0.33 for i in car.spin_dof.values()]
    assert 5.0 < st.speed < 8.0 and min(wheels) > 0.5 * st.speed  # braking hard, not locked
    for _ in range(1500):
        car.apply(0.002)
        mujoco.mj_step(m, d)
    st = car.state(0.05)
    assert abs(st.speed) < 0.3 and math.degrees(st.yaw) > 11.0  # stopped, and it turned on the way
