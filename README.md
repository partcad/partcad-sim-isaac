# PartCAD plugin: Isaac Sim (NVIDIA PhysX 5, on the GPU)

A [PartCAD](https://github.com/partcad/partcad) simulation plugin that runs a
PartCAD part, assembly or scene in [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim)
6.2, headless, and reports in the vocabulary PartCAD's MuJoCo, Gazebo, SAPIEN and
PyBullet plugins report in, so a `validation:` reads the same against each.

```yaml
dependencies:
  sim-isaac:
    type: git
    url: https://github.com/partcad/partcad-sim-isaac.git

parts:
  block:
    type: basic
    cuboid: [20, 20, 20]
    qual:
      sim:
        rests:
          path: sim-isaac:isaac
          offset: [[0, 0, 10], [0, 0, 1], 0]
          validation: |
            abs(after["bodies"]["subject"]["pos"][2] - before["bodies"]["subject"]["pos"][2]) < 0.5
```

## What it needs

- **An NVIDIA GPU.** Isaac Sim does not start without one. The plugin says so
  (`gpu: true`), so PartCAD runs it where it can reach the GPU, and skips its
  check on a machine with none. Isaac Sim 6.2 asks for 32 GB of memory and 16 GB
  of video memory for its own workloads; a scene of a few bodies needs far less.
- **NVIDIA's licence accepted.** Isaac Sim does not start until whoever runs it
  has accepted the [NVIDIA Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html).
  The plugin never accepts it for you: it starts Isaac Sim only where a
  simulation's `params:` say `accept_nvidia_eula: true`, or where
  `OMNI_KIT_ACCEPT_EULA=YES` is in PartCAD's environment -- which reaches a
  sandbox on the host, not one in a container. Otherwise the run fails, saying
  so.
- **Python 3.12 and NVIDIA's package index.** The sandbox installs the least of
  Isaac Sim a run needs -- Kit with its physics and USD extension caches, the
  core, the asset importers and the robot schema; not the GUI, ROS, replicator
  or RL -- from `https://pypi.nvidia.com` besides PyPI (`pythonIndexUrls`). Over
  10 GB, once per sandbox.

All three need a PartCAD with partcad/partcad#1066 (the URDF sidecar and the
scene's world) and partcad/partcad#1067 (`gpu`, `pythonIndexUrls`, the no-GPU
skip).

## Where it runs: a container, or the host

**With Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)**,
PartCAD runs it in a container of `ghcr.io/partcad/partcad-sim-isaac`, the image
this plugin names (`dockerImage`), handed every GPU and every driver capability.
The image is what Isaac Sim needs of a machine that the machine may not have --
Ubuntu 24.04's glibc, CPython 3.12 with `venv`, the Vulkan loader and the GL and
X libraries Kit loads (`container/Dockerfile`) -- so the host needs nothing but
the driver, Docker and the toolkit: no Python 3.12, no conda, no glibc 2.35.

**Without them** -- no Docker, no toolkit, or `pythonSandbox` set to `conda` or
`venv` -- it runs in a sandbox on the host, a conda environment (or a virtual
one) of Python 3.12, which reaches the GPU as any program there does. A
`pythonSandbox: docker` somebody set on a machine with no toolkit is obeyed, and
the run says it has no GPU there.

Either way Isaac Sim is installed into the sandbox from NVIDIA's index, once,
into a directory on the host that outlives any container: **the image carries
none of NVIDIA's software**, so whoever runs the plugin installs it under their
own acceptance of NVIDIA's licence. Both routes are what partcad/partcad#1067
added; PartCAD says so, once, when it runs the plugin on the host rather than in
a container, and why.

## How a scene reaches Isaac Sim

The scene goes in as **URDF**, written by PartCAD's own exporter with the names
sidecar beside it, split into the pieces a loader can take -- the world with what
is welded to it, and every free body on its own ('urdf_scene.py', shared with the
SAPIEN and PyBullet plugins) -- and each piece is converted to USD by Isaac Sim's
own URDF importer (NVIDIA's `urdf-usd-converter`). The pieces are referenced into
one stage, the physics variant selected, each free body started where the sidecar
says, every joint at its starting value. PhysX is stepped directly
(`simulate`/`fetch_results`), with no timeline and no renderer, and every reading
is PhysX's own through Isaac Sim's tensors API.

**Isaac Sim runs in a process of its own** (`isaac_run.py`): Kit ends the process
it runs in when it shuts down, and the plugin still has to answer PartCAD
afterwards. The plugin starts it with the same interpreter, within the run's
budget, kills it and everything it started when the budget is spent, and keeps
what Kit writes in `isaac.log` in the run's directory. Isaac Sim is started with
an app of the plugin's own, written into the run's directory -- USD, PhysX, the
URDF importer and the run loop, 67 extensions where Isaac Sim's own apps start
several hundred -- and is up in under two seconds.

## What a run reports

`time`; `bodies.<name>.pos` (mm), `quat` (`w x y z`); `joints.<name>` (`type`,
`pos`, `vel` in degrees or mm, `effort`), read back through each joint's map by
PartCAD's `kinematics.reading()`; each body's `mass`, `com`, `acc`, `angvel`,
`angacc`, `loads`; `samples`, `parts`, `warnings`, `notes`.

| `kind` | From PhysX, through the tensors API |
| --- | --- |
| `gravity` | `m g` at the centre of mass |
| `joint` | the link's incoming joint force, which the tensors API states in the child's joint frame |
| `fixed` | the same for a body welded to the world -- but for the root of an articulation welded to the world, whose weld PhysX makes its fixed base and reports no force for: that one is stated as what holds everything else on the body (`balance: true`) |
| `contact` | every pair of bodies' normal and friction forces (the tensors API's rigid contact view), at the force-weighted centre of the normal points, with the moment of every point and friction anchor about it; `from` is `world` for the ground |
| `buoyancy` | the lift this plugin applies |

The acceleration is PhysX's own (`get_link_accelerations`), at the centre of mass
and with gravity in it, so a body's loads add up to its mass times its
acceleration exactly, not to the difference of two velocities.

## What PhysX is told, and why

What the SAPIEN plugin tells it, PhysX being PhysX:

| | Isaac Sim's or PhysX's own | This plugin |
| --- | --- | --- |
| a body's friction | none (the converter writes no physics material) | its material's `mu` (URDF `<gazebo><mu1>`), static and dynamic alike; 1.0 where none is stated |
| how two sides combine | the mean | the mean (`frictionCombineMode: average`) |
| restitution | -- | nought |
| link damping | 0.05 angular | nought: with it the pendulum passes the bottom at 567.02 deg/s, not 567.41 |
| joint friction, armature | -- | nought; a URDF `<dynamics friction>` is reported, not modelled |
| joint damping | -- | URDF's `<dynamics damping>`, as a drive with no stiffness |
| sleeping | after a while at rest | never |
| solver | TGS | TGS, 16 position and 4 velocity iterations |
| step | -- | 1 ms (`timestep`) |
| ground | -- | a plane at z = 0, friction 1.0 (`ground: false`) |

A moving mesh collides as its **convex hull** (the converter's `convexHull`
approximation).

**One detail of starting a run**: PhysX parses the stage on its first step, and
only then can its state be read. A step of no length would move nothing -- but
PhysX pushes apart what touches at the overlap divided by the step, so a block set
down on another, touching to the last bit, was thrown off it at a metre a second.
The first step is a real one, and every body is put back where it started, at
rest, before anything is read.

## What it cannot run

URDF's `planar` joint, which NVIDIA's converter has no joint for, is refused
before Isaac Sim is started, as is a `mimic` or a link with no `<inertial>`.
PartCAD's URDF export already refuses a cylindrical, screw, universal, ball or
composite joint. MuJoCo runs all of them.

## A fluid

PhysX models no fluid: a scene's `medium:` is Archimedes' lift at every body's
centre of buoyancy, from what PartCAD measured it to displace, and the run warns
that the drag is not modelled.

## Precision

PhysX keeps its state in single precision: a joint started at 90 degrees reads
90.0000025. Compare a start to within 1e-4, not 1e-6.

## The poses PartCAD draws the run from

A PartCAD that draws a run itself (0.10.129 on, reading `feed: poses` on this
package's declaration) asks for no picture and no video. It asks instead for
the run's *poses*: where every body is, at 25 frames a second of simulated
time, and each joint's position - written as Isaac Sim steps, frame by frame
into the spool its request names, so that PartCAD takes each frame while the
run is still going, and draws the run from any viewpoint, at any size, over any
stretch of it, afterwards and without running it again (`urdf_scene.Feed`). A
frame is the first step at or past its instant, as a video's frame is; a body's
pose is the one the run's readings report, under PartCAD's name, in
millimetres; a joint's position is its reading's, in degrees or millimetres
from PartCAD's zero. Before the first frame, the feed's manifest names the
bodies, says what this plugin added to the scene PartCAD wrote - the ground, a
plane through the origin facing up - and the step, the gravity and the length
of the run, so that what PartCAD draws is what Isaac Sim saw.

With it, `pc qual sim render` draws the run from any `--view`, writes it as an
animated glTF (`-t glb`), and `pc qual sim export -t csv` writes its
trajectory. A PartCAD from before asks for the pictures and the video, which
this package still draws (on the CPU, from the URDF's own meshes, as the PyBullet and PhysX plugins draw them).

## What a run keeps

A run also keeps the scene Isaac Sim was started with, for the next tool, in
PartCAD's record of the run - the directory the scene was exported into
(`urdf_scene.keep`):

| type | what it is |
| --- | --- |
| `urdf` | the URDF PartCAD wrote, the meshes it refers to (`<scene>_meshes/` unless a package's export put them elsewhere: read from the URDF, not assumed) and the sidecar of PartCAD's names (`<scene>.urdf.names.json`) |
| `log` | what Isaac Sim wrote while it ran (`isaac.log`) |

```shell
pc qual sim export -t urdf :block       # block.<simulation>.urdf/: the scene, its meshes, its names
pc qual sim export -t log :block        # what Isaac Sim wrote
```

It is handed out as PartCAD wrote it, so the `urdf` directory opens in any
tool that reads URDF as it is - not the pieces Isaac Sim is handed one free
body at a time (see "How a scene reaches Isaac Sim"), which name their meshes
where they are on the machine that ran. A URDF has nowhere to say the step and
the gravity a run used; the record's states and `pc qual sim export -t yaml`
do. A file reached through a link is not kept, and the run says so in a
warning. `keeps:` on the `simulation:` declaration says the same, so any other
type is refused before anything runs. The record is cached with the run, so
exporting a run that has not changed runs nothing.

## The image

```shell
docker build -t ghcr.io/partcad/partcad-sim-isaac:latest container   # a name present locally is used before any pull
container/check.sh ghcr.io/partcad/partcad-sim-isaac:latest
```

`.github/workflows/image.yml` builds and checks it on every change and publishes
it from `main`. It runs nothing of Isaac Sim's on GitHub's runners, which have no
GPU.

## Development

```shell
python3.12 -m venv isaac && . isaac/bin/activate
pip install --extra-index-url https://pypi.nvidia.com "isaacsim[extscache]==6.2.0.0" isaacsim-core==6.2.0.0 isaacsim-asset==6.2.0.0 isaacsim-robot==6.2.0.0
pip install pytest pyyaml imageio-ffmpeg "partcad @ git+https://github.com/partcad/partcad@devel"
OMNI_KIT_ACCEPT_EULA=YES pytest -v      # only once you have accepted NVIDIA's licence
```

`test_urdf_scene.py` needs nothing; `test_isaac.py` needs Isaac Sim, a GPU and
the licence accepted, and skips without any of them; `test_simulations.py` runs
every claim the package in `tests/data` declares through PartCAD, and one run
drawn from its poses with its scene and its log in its record. GitHub's own
runners have no GPU, so CI runs the first and a GPU runner the rest.

`urdf_scene.py`, `snapshot_raster.py`, `test_urdf_scene.py` and `conftest.py` are
copies of files shared with PartCAD's other URDF plugins.
