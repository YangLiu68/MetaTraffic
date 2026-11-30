import hashlib

import numpy as np

from metatraffic3d.assets import AssetLibrary
from metatraffic3d.world import build_world

from .conftest import small_cfg


def _digest(w) -> str:
    h = hashlib.sha256()
    for b in w.buildings:
        h.update(np.round(np.asarray(b.footprint.exterior.coords), 3).tobytes())
        h.update(f"{b.floors}{b.style}{b.zone}".encode())
    for e in w.net.edges:
        h.update(np.round(e.center.pts, 3).tobytes())
    for m in w.scene.meshes:
        h.update(np.round(m.vertices, 2).tobytes())
    return h.hexdigest()


def test_same_seed_same_city_and_different_seed_differs():
    lib = AssetLibrary("procedural")
    a = build_world(small_cfg(3), assets=lib)
    b = build_world(small_cfg(3), assets=lib)
    c = build_world(small_cfg(8), assets=lib)
    assert _digest(a) == _digest(b)
    assert _digest(a) != _digest(c)
    assert a.profile == b.profile


def test_profile_can_be_pinned_and_terrain_follows_it():
    lib = AssetLibrary("procedural")
    flat = build_world(small_cfg(3, terrain="flat"), with_meshes=False, assets=lib)
    hilly = build_world(small_cfg(3, terrain="steep"), with_meshes=False, assets=lib)
    assert flat.terrain.stats()["max_height_m"] == 0.0
    assert hilly.profile.terrain == "steep" and hilly.terrain.stats()["max_height_m"] > 5.0


def test_districts_buildings_and_junction_control(small_world):
    w = small_world
    assert {b.zone for b in w.buildings} <= {"cbd", "commercial", "residential", "industrial"}
    assert all(b.height > 0 for b in w.buildings)
    assert set(w.controls) <= {"none", "signal", "all_stop", "two_stop"}
    assert sum(v for k, v in w.controls.items() if k != "none") > 0
    groups = {m.group for m in w.scene.meshes}
    assert {"road", "sidewalk", "marking", "building", "ground"} <= groups


def test_every_signalled_approach_sees_its_own_light_ahead(small_world):
    """Near-side head by the stop line plus a far-side head across the junction (US MUTCD), both
    facing the approach; the lenses face it too, so no colour shows to the side."""
    import math

    w, net = small_world, small_world.net
    heads: dict[int, list] = {}
    for sh in w.signals:
        heads.setdefault(sh.de_in, []).append(sh)
    assert heads
    two = 0
    for de_id, hs in heads.items():
        de = net.dedges[de_id]
        x, y, h = de.center.pose_at(max(de.s1 - 1.0, 0.0))
        assert 1 <= len(hs) <= 2
        ahead = []
        for sh in hs:
            assert abs((sh.yaw - (h + math.pi) + math.pi) % (2 * math.pi) - math.pi) < 1e-6  # faces the traffic
            lx, ly, _ = sh.lamps[0]
            ahead.append((lx - x) * math.cos(h) + (ly - y) * math.sin(h))
        assert min(ahead) < 2.0  # the near-side head stands by the stop line
        if len(hs) == 2:
            two += 1
            assert max(ahead) > 6.0  # the far-side one across the junction
    assert two >= 0.6 * len(heads)


def test_physics_ground_reaches_past_the_map_edge(tmp_path):
    # roads run along the map edge; a car that strays a few metres past it must not fall through
    import pytest

    mujoco = pytest.importorskip("mujoco")
    from metatraffic3d.backends.mujoco.scene import HFIELD_PAD, VehicleSlots, build_mjcf

    lib = AssetLibrary("procedural")
    w = build_world(small_cfg(3, terrain="steep"), with_meshes=False, assets=lib)
    xs, ys, h = w.terrain.grid(8.0, HFIELD_PAD)
    xmin, ymin, xmax, ymax = w.bounds
    assert xs[0] <= xmin - HFIELD_PAD and xs[-1] >= xmax + HFIELD_PAD and ys[0] <= ymin - HFIELD_PAD
    m = mujoco.MjModel.from_xml_path(build_mjcf(w, str(tmp_path), lib, VehicleSlots(npc=0, parked=False, props=False)))
    hf = m.geom("ground_collision")
    lo_x = m.geom_pos[hf.id][0] - m.hfield_size[0][0]
    hi_y = m.geom_pos[hf.id][1] + m.hfield_size[0][1]
    assert lo_x <= xmin - HFIELD_PAD + 0.01 and hi_y >= ymax + HFIELD_PAD - 0.01  # the MJCF keeps 2 decimals
