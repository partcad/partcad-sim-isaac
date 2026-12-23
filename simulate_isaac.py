#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""The Isaac Sim simulation plugin: a PartCAD scene run in NVIDIA Isaac Sim's PhysX (see 'partcad.yaml').

Runs a scene under gravity for a while and says where everything ended up,
what every joint read and what acted on every body -- the vocabulary the
MuJoCo, Gazebo, SAPIEN and PyBullet plugins share, so that one ``validation:``
reads the same against each.

The scene arrives as **URDF**, written by PartCAD's own exporter, with the
names sidecar beside it; the scene's gravity and fluid arrive in the request as
``world``. Isaac Sim reads URDF through its own importer, which converts it to
USD with NVIDIA's physics schemas -- so the run is PartCAD's URDF, as NVIDIA's
converter turns it into what Isaac Sim simulates, in PhysX 5 on the GPU's
machine.

**Isaac Sim runs in a process of its own** ('isaac_run.py'), started here with
the same interpreter: Kit, the application Isaac Sim is, ends the process it
runs in when it shuts down, and this script still has to answer PartCAD's
wrapper afterwards. What is checked before Kit is started is checked here --
what PhysX cannot run, an absurd run, NVIDIA's licence -- so a refusal costs no
start of Kit; the run's budget bounds the child too, which is killed with
everything it started when it is spent.

**NVIDIA's licence.** Isaac Sim does not start until whoever runs it has
accepted the NVIDIA Omniverse License Agreement. This plugin never accepts it
on anybody's behalf: it starts Isaac Sim with ``OMNI_KIT_ACCEPT_EULA=YES`` only
where the run's parameters say ``accept_nvidia_eula: true`` -- a statement, by
whoever wrote it into their package or their run, that they accept it -- or
where its environment already says so, which is PartCAD's own for a sandbox on
the host and not for one in a container, whose environment is the image's.
Otherwise the run fails, saying which to do.

**What PhysX is told** is what the SAPIEN plugin tells it, PhysX being PhysX:
no link or joint damping or friction PartCAD did not state, no restitution,
nothing sleeping, 16 position and 4 velocity iterations, a body's friction its
material's (1.0 where none is stated), the mean of the two sides of a contact,
and a joint's damping as a drive with no stiffness. See README.md.
"""

import json
import os
import subprocess
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import urdf_scene  # noqa: E402

ENGINE = "Isaac Sim (PhysX)"

# PhysX's step when the run states none, its solver iterations: SAPIEN's,
# for the reasons simulate_sapien.py gives.
DEFAULT_TIMESTEP = 0.001
DEFAULT_POSITION_ITERATIONS = 16
DEFAULT_VELOCITY_ITERATIONS = 4

SUPPORTED = ("fixed", "revolute", "continuous", "prismatic")
UNSUPPORTED_WHY = {
    "planar": "NVIDIA's URDF converter has no planar joint to write it as",
}
WAYS_ON = (
    "Simulate it in MuJoCo (sim-mujoco), which runs every joint PartCAD has, or model the body the joint abstracts"
    " and join it by revolute and prismatic joints"
)

# What this plugin says it can do, when PartCAD asks: friction one coefficient a
# part, which is all a URDF states of it.
CAPS = {"friction": ["part"]}

# The environment variable Isaac Sim reads to start without asking whether its
# licence is accepted.
EULA_VARIABLE = "OMNI_KIT_ACCEPT_EULA"

# What Kit writes while it runs, kept in the run's directory: a great deal, and
# the end of it is what a failure is reported with.
LOG = "isaac.log"
LOG_TAIL = 40


def _iterations(request, name, default):
    value = request.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value) or not 1 <= value <= 255:
        raise ValueError("'%s' is %r: PhysX takes a whole number of iterations from 1 to 255" % (name, value))
    return int(value)


def _eula_accepted(request):
    stated = str(os.environ.get(EULA_VARIABLE, "")).strip().upper()
    return stated in ("YES", "Y", "TRUE", "1") or request.get("accept_nvidia_eula") is True


def process(path, request):
    if request.get("api") == "caps":
        return {"success": True, "caps": CAPS}
    started = time.monotonic()
    scene_file = request["scene_file"]
    world = urdf_scene.Scene(scene_file)
    refused = world.refusals(SUPPORTED, ENGINE, UNSUPPORTED_WHY)
    for name, joint in world.urdf.joints.items():
        if joint.mimic is not None:
            refused.append("the joint '%s' mimics another, which this plugin does not run" % name)
    children = {joint.child for joint in world.urdf.joints.values()}
    for name, link in world.urdf.links.items():
        if name != urdf_scene.WORLD and not link.mass and name in children:
            refused.append("the link '%s' has no <inertial>, which only a URDF written for its kinematics has" % name)
    if refused:
        raise urdf_scene.Refused("%s cannot run this scene: %s. %s" % (ENGINE, "; ".join(refused), WAYS_ON))
    # Refused here rather than in the child, so that a run asked for something
    # absurd costs no start of Isaac Sim.
    urdf_scene.run_parameters(request, DEFAULT_TIMESTEP)
    iterations = (
        _iterations(request, "position_iterations", DEFAULT_POSITION_ITERATIONS),
        _iterations(request, "velocity_iterations", DEFAULT_VELOCITY_ITERATIONS),
    )
    if not _eula_accepted(request):
        raise RuntimeError(
            "Isaac Sim does not start until NVIDIA's Omniverse License Agreement is accepted, and this plugin never"
            " accepts it on anybody's behalf. Read it (https://docs.isaacsim.omniverse.nvidia.com/latest/common/"
            "NVIDIA_Omniverse_License_Agreement.html) and, if you accept it, say 'accept_nvidia_eula: true' in the"
            " simulation's 'params:' -- or set %s=YES in PartCAD's environment, which reaches a sandbox on the host"
            " and not one in a container" % EULA_VARIABLE
        )

    directory = path or os.path.dirname(scene_file)
    child_request = dict(request)
    child_request.update(
        {
            "_directory": directory,
            "_default_timestep": DEFAULT_TIMESTEP,
            "_iterations": list(iterations),
            "_elapsed": time.monotonic() - started,
        }
    )
    request_file = os.path.join(directory, "isaac.request.json")
    answer_file = os.path.join(directory, "isaac.answer.json")
    with open(request_file, "w", encoding="utf-8") as f:
        json.dump(child_request, f)
    if os.path.exists(answer_file):
        os.remove(answer_file)

    environment = dict(os.environ)
    environment[EULA_VARIABLE] = "YES"
    # The helpers this script imports, where it found them: PartCAD's own
    # ('kinematics', 'naming') and this package's.
    environment["PYTHONPATH"] = os.pathsep.join(
        [os.path.dirname(os.path.abspath(__file__))]
        + [entry for entry in sys.path if entry and os.path.isdir(entry)]
        + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
    )
    budget = urdf_scene.budget_of(request)
    deadline = None if budget is None else max(1.0, budget - (time.monotonic() - started) - 5.0)
    log_path = os.path.join(directory, LOG)
    with open(log_path, "wb") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "isaac_run.py"),
                request_file,
                answer_file,
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            cwd=directory,
            start_new_session=True,
        )
        try:
            child.wait(timeout=deadline)
        except subprocess.TimeoutExpired:
            _kill(child)
            raise urdf_scene.OutOfTime(
                "Isaac Sim did not finish within the run's budget of %g s, and was stopped. Give it longer with"
                " 'timeout' in the simulation's 'params:', or shorten 'duration'" % budget
            )
    answer = None
    if os.path.exists(answer_file):
        with open(answer_file, encoding="utf-8") as f:
            answer = json.load(f)
    if not isinstance(answer, dict):
        raise RuntimeError(
            "Isaac Sim ended (exit status %s) without an answer. The end of what it wrote:\n%s"
            % (child.returncode, _tail(log_path))
        )
    if not answer.get("success"):
        kind = answer.get("kind")
        message = answer.get("exception") or "Isaac Sim's run failed"
        for name in ("Refused", "OutOfTime", "Diverged"):
            if kind == name:
                raise getattr(urdf_scene, name)(message.split(": ", 1)[-1])
        raise RuntimeError("%s\n%s" % (message, answer.get("traceback") or _tail(log_path)))
    # The scene Isaac Sim was started with, and what it wrote while it ran,
    # kept for 'pc qual sim export -t urdf' and '-t log' - here, once the log
    # is closed.
    warnings = []
    urdf_scene.keep(request, scene_file, warnings, log=[log_path])
    if warnings:
        answer["warnings"] = list(answer.get("warnings") or []) + warnings
    return answer


def _kill(child):
    """Stop the child and everything it started: it leads a process group of its own."""
    import signal

    try:
        os.killpg(child.pid, signal.SIGKILL)
    except (OSError, AttributeError):
        child.kill()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _tail(path, lines=LOG_TAIL):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(nothing)"
