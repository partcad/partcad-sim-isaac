#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What a run in Isaac Sim says (see 'simulate_isaac.py' and 'isaac_run.py').

The scenes in 'tests/fixtures' are what PartCAD's URDF exporter wrote for a
simulation: the pendulum of PartCAD's 'examples/feature_simulate_joints' welded
down in a world of 9.81 m/s^2, the PTFE stack of 'examples/feature_simulate',
and the float of its tank. Each claim is a closed form, as for the SAPIEN and
PyBullet plugins.

Isaac Sim, an NVIDIA GPU and NVIDIA's licence accepted (OMNI_KIT_ACCEPT_EULA=YES
in the environment) are needed for all of it, and the file is skipped without
any of the three. Every run starts Isaac Sim, so each scene is run once per
session and its result read by every test that needs it.
"""

import math
import os
import shutil

import pytest

pytest.importorskip("isaacsim")
pytest.importorskip("kinematics", reason="PartCAD's sandbox helpers ('wrappers') are not installed")
if str(os.environ.get("OMNI_KIT_ACCEPT_EULA", "")).upper() not in ("YES", "Y", "TRUE", "1"):
    pytest.skip("NVIDIA's licence is not accepted here (OMNI_KIT_ACCEPT_EULA)", allow_module_level=True)
if shutil.which("nvidia-smi") is None:
    pytest.skip("no NVIDIA GPU here", allow_module_level=True)

import simulate_isaac  # noqa: E402
import urdf_scene  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "tests", "fixtures")
G = 9.81
I_PER_M = 0.3**2 / 3 + 0.01**2 / 12
D = 0.15
BOTTOM_SPEED = math.degrees(math.sqrt(2 * G * D / I_PER_M))  # 567.41 deg/s
BOTTOM_TIME = 1.854075 * math.sqrt(I_PER_M / (G * D))  # 0.26477 s
EARTH = {"gravity": [0.0, 0.0, -9.81]}
TILTED = {"gravity": [2.539, 0.0, -9.476]}
WATER = {"gravity": [0.0, 0.0, -9.81], "medium": {"material": "water", "density": 999.1, "viscosity": 0.001138}}


def run(directory, fixture, **request):
    shutil.copytree(os.path.join(FIXTURES, fixture), directory)
    request.setdefault("scene_file", os.path.join(str(directory), "scene.urdf"))
    return simulate_isaac.process(str(directory), request)


@pytest.fixture(scope="session")
def pendulum(tmp_path_factory):
    return run(
        tmp_path_factory.mktemp("isaac") / "pendulum",
        "pendulum",
        world=EARTH,
        duration=0.6,
        samples=599,
        timestep=0.0005,
    )


@pytest.fixture(scope="session")
def resting(tmp_path_factory):
    return run(tmp_path_factory.mktemp("isaac") / "resting", "slippery", world=EARTH, duration=1.0)


@pytest.fixture(scope="session")
def tilted(tmp_path_factory):
    return run(tmp_path_factory.mktemp("isaac") / "tilted", "slippery", world=TILTED, duration=3.0)


@pytest.fixture(scope="session")
def floating(tmp_path_factory):
    return run(tmp_path_factory.mktemp("isaac") / "floating", "float", world=WATER, duration=0.2)


def loads_of(reading, body, kind=None, source=None):
    return [
        entry
        for entry in reading["bodies"][body]["loads"]
        if (kind is None or entry["kind"] == kind) and (source is None or entry["from"] == source)
    ]


def total(loads, key="force"):
    return [sum(entry[key][axis] for entry in loads) for axis in range(3)]


def test_a_pendulum_released_level_passes_the_bottom_at_the_speed_and_the_time_its_fall_gives_it(pendulum):
    swing = pendulum["before"]["joints"]["swing"]
    assert swing["type"] == "revolute" and swing["pos"] == pytest.approx(90.0, abs=1e-4)
    samples = pendulum["samples"]
    assert max(abs(s["joints"]["swing"]["vel"]) for s in samples) == pytest.approx(BOTTOM_SPEED, rel=0.005)
    crossing = min(
        a["time"]
        + (b["time"] - a["time"])
        * a["joints"]["swing"]["pos"]
        / (a["joints"]["swing"]["pos"] - b["joints"]["swing"]["pos"])
        for a, b in zip(samples, samples[1:])
        if a["joints"]["swing"]["pos"] > 0 >= b["joints"]["swing"]["pos"]
    )
    assert crossing == pytest.approx(BOTTOM_TIME, rel=0.005)
    assert set(pendulum["before"]["bodies"]) == {"subject", "bar"}
    assert pendulum["simulator"] == "isaacsim" and pendulum["units"] == "mm"


def test_the_joint_carries_the_bar_and_the_weld_carries_everything(pendulum):
    bottom = max(pendulum["samples"], key=lambda s: abs(s["joints"]["swing"]["vel"]))
    bar = bottom["bodies"]["bar"]
    (held,) = loads_of(bottom, "bar", "joint", "subject")
    omega = math.radians(bottom["joints"]["swing"]["vel"])
    assert held["joint"] == "swing"
    assert held["force"][2] == pytest.approx(bar["mass"] * (G + omega**2 * D), rel=0.01)
    frame = bottom["bodies"]["subject"]
    (weld,) = loads_of(bottom, "subject", "fixed", "world")
    # PhysX reports no force for an articulation's weld to the world: it is what
    # holds everything else on the body, which is said.
    assert weld.get("balance") is True
    assert weld["force"][2] == pytest.approx(frame["mass"] * G + held["force"][2], rel=0.01)


def test_the_loads_on_a_moving_body_add_up_to_its_mass_times_its_acceleration(pendulum):
    """Isaac Sim reports the acceleration itself, so they add up exactly, not to a step's difference."""
    for reading in pendulum["samples"][50::100]:
        bar = reading["bodies"]["bar"]
        force = total(bar["loads"])
        expected = [bar["mass"] * a for a in bar["acc"]]
        assert force == pytest.approx(expected, abs=1e-3 * bar["mass"] * G)


def test_a_block_on_the_floor_is_held_up_by_its_weight_and_stays_where_it_was_put(resting):
    for name in ("bottom", "top"):
        assert resting["after"]["bodies"][name]["pos"][2] == pytest.approx(
            resting["before"]["bodies"][name]["pos"][2], abs=0.5
        )
    after = resting["after"]
    top = after["bodies"]["top"]
    (under_top,) = loads_of(after, "top", "contact", "bottom")
    assert under_top["force"][2] == pytest.approx(top["mass"] * G, rel=0.02)
    (under_bottom,) = loads_of(after, "bottom", "contact", "world")
    assert under_bottom["force"][2] == pytest.approx(2 * top["mass"] * G, rel=0.02)
    # The two ends of one contact are one force, turned round.
    (on_bottom,) = loads_of(after, "bottom", "contact", "top")
    assert on_bottom["force"] == pytest.approx([-v for v in under_top["force"]])


def test_in_a_world_tilted_15_degrees_ptfe_slides_off_ptfe(tilted):
    before, after = tilted["before"]["bodies"], tilted["after"]["bodies"]
    assert before["top"]["pos"][2] - after["top"]["pos"][2] > 5.0
    assert abs(after["bottom"]["pos"][0] - before["bottom"]["pos"][0]) < 5.0


def test_a_float_rises_at_the_rate_its_lift_and_its_weight_give_it_and_the_drag_is_said_to_be_missing(floating):
    body = floating["after"]["bodies"]["subject"]
    assert body["acc"][2] == pytest.approx((999.1 * 8e-6 - 0.003) * G / 0.003, rel=0.01)
    assert floating["before"]["bodies"]["subject"]["pos"][2] == pytest.approx(100.0, abs=1e-3)
    (lift,) = loads_of(floating["after"], "subject", "buoyancy")
    assert lift["force"][2] == pytest.approx(999.1 * 8e-6 * G, rel=1e-6)
    assert any("drag is not modelled" in warning for warning in floating["warnings"])


def test_asked_what_it_can_do_it_says_friction_one_coefficient_a_part(tmp_path):
    assert simulate_isaac.process(str(tmp_path), {"api": "caps"}) == {"success": True, "caps": {"friction": ["part"]}}


def test_a_joint_it_cannot_run_is_refused_before_isaac_sim_is_started(tmp_path):
    directory = tmp_path / "planar"
    shutil.copytree(os.path.join(FIXTURES, "pendulum"), directory)
    path = directory / "scene.urdf"
    path.write_text(path.read_text().replace('type="revolute"', 'type="planar"'))
    with pytest.raises(urdf_scene.Refused, match=r"'swing'.*'planar'.*MuJoCo"):
        simulate_isaac.process(str(directory), {"scene_file": str(path), "world": EARTH, "duration": 0.1})
    assert not (directory / "isaac.log").exists()


def test_without_nvidia_s_licence_accepted_it_does_not_start_isaac_sim(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    directory = tmp_path / "eula"
    shutil.copytree(os.path.join(FIXTURES, "pendulum"), directory)
    with pytest.raises(RuntimeError, match="License Agreement"):
        simulate_isaac.process(str(directory), {"scene_file": str(directory / "scene.urdf"), "world": EARTH})
    assert not (directory / "isaac.log").exists()
