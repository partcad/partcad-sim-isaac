#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""One Isaac Sim run, in a process of its own: what 'simulate_isaac.py' starts.

Isaac Sim is an application -- NVIDIA's Kit, with PhysX, USD and their
extensions -- that a Python process starts ('SimulationApp') and that ends the
process when it is closed: its shutdown leaves by '_exit', so nothing after it
runs. A plugin's 'process()' has to return its answer to PartCAD's wrapper
afterwards, so Kit never runs in the wrapper's process: 'simulate_isaac.py'
starts this script with the same interpreter, hands it the request in a file,
and reads its answer from another; this script starts Kit, runs the scene,
writes the answer, and lets Kit end the process.

    python isaac_run.py <request.json> <answer.json>

The scene is PartCAD's URDF, split by 'urdf_scene' into the pieces a loader can
take -- the world with what is welded to it, and one per free body -- each
converted to USD by Isaac Sim's own URDF importer (NVIDIA's urdf-usd-converter),
then referenced into one stage with its PhysX variant selected, started where
the sidecar says, and stepped by PhysX directly ('simulate' and
'fetch_results'), a step of 'timestep' at a time, with no timeline and no
renderer. Every reading is read from PhysX's own state through Isaac Sim's
tensors API ('omni.physics.tensors'): link transforms, velocities and
accelerations, joint positions and velocities, each joint's incoming force, and
every contact between two bodies, the ground included.

What PhysX is told is said in 'simulate_isaac.py', and in README.md.
"""

import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import urdf_scene  # noqa: E402

GROUND_PATH = "/World/partcad_ground"
SCENE_PATH = "/World/physicsScene"


def kit_file(directory):
    """The app this run starts: the least of Isaac Sim a simulation needs, written into 'directory'.

    USD, PhysX with its tensors API, Isaac Sim's URDF importer and its run
    loop; no renderer, no window, no extension a run does not use -- Isaac
    Sim's own apps start several hundred. Written with the paths of this
    installation of Isaac Sim's extensions spelled out, so that it can live in
    the run's directory rather than beside Isaac Sim's own apps.
    """
    import isaacsim

    root = os.path.dirname(os.path.abspath(isaacsim.__file__))
    folders = [os.path.join(root, name) for name in ("apps", "exts", "extscache", "extsUser", "extsDeprecated")]
    text = """[package]
title = "PartCAD: Isaac Sim physics"
version = "1.0.0"
description = "What a PartCAD simulation needs of Isaac Sim: USD, PhysX and the URDF importer, headless"

[dependencies]
"omni.kit.loop-isaac" = {}
"omni.usd" = {}
"omni.physx" = {}
"omni.physics.tensors" = {}
"omni.physics.physx" = {}
"isaacsim.asset.importer.urdf" = {}
"isaacsim.core.simulation_manager" = {}

[settings.app]
name = "PartCAD Isaac physics"
version = "1.0.0"
settings.persistent = false
enableDeveloperWarnings = false
vulkan = true
window.enabled = false
runLoops.main.rateLimitEnabled = false
runLoops.main.manualModeEnabled = true
player.useFixedTimeStepping = false

[settings.app.exts.folders]
'++' = [%s]
""" % ", ".join(json.dumps(folder) for folder in folders)
    path = os.path.join(directory, "partcad.isaac.kit")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def main(request_path, answer_path):
    with open(request_path, encoding="utf-8") as f:
        request = json.load(f)
    started = time.monotonic() - float(request.get("_elapsed") or 0.0)
    directory = request["_directory"]
    answer = {"success": False, "exception": "Isaac Sim did not answer"}
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True}, experience=kit_file(directory))
    try:
        answer = run(request, directory, started)
    except Exception as e:  # pylint: disable=broad-except
        answer = {
            "success": False,
            "exception": "%s: %s" % (type(e).__name__, e),
            "kind": type(e).__name__,
            "traceback": traceback.format_exc(),
        }
    with open(answer_path, "w", encoding="utf-8") as f:
        json.dump(answer, f)
    sys.stdout.flush()
    sys.stderr.flush()
    app.close()


#
# The stage
#


def import_pieces(world, directory, warnings):
    """Every piece as USD, by Isaac Sim's own URDF importer: [(piece, its USD file)]."""
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    pieces = world.write_pieces(directory)
    converted = []
    for index, piece in enumerate(pieces):
        config = URDFImporterConfig(
            urdf_path=piece.path,
            usd_path=os.path.join(directory, "usd", "piece_%d" % index),
            merge_fixed_joints=False,
            collision_type="Convex Hull",
            # The welded piece as the URDF says, hung off 'world' by a fixed
            # joint; a free body's piece free -- the importer welds the root of
            # a URDF with nothing above it to the world unless told it floats.
            fix_base=None if piece.fixed else False,
        )
        converted.append((piece, URDFImporter(config).import_urdf()))
    return converted


def build_stage(world, converted, request, gravity, timestep):
    """The stage: every piece referenced at its start with its PhysX variant, a physics scene, the ground."""
    import omni.usd
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.DefinePrim("/World", "Xform")
    roots = []
    for index, (piece, usd) in enumerate(converted):
        prim = stage.DefinePrim("/World/piece_%d" % index, "Xform")
        prim.GetReferences().AddReference(usd)
        # The converter writes the physics as a variant: 'physics', the USD
        # Physics schema everything reads, and -- where it has PhysX's own
        # settings to add, as for a piece with joints -- 'physx' over it.
        variants = prim.GetVariantSets().GetVariantSet("Physics")
        names = variants.GetVariantNames()
        for name in ("physx", "physics"):
            if name in names:
                variants.SetVariantSelection(name)
                break
        else:
            raise RuntimeError("NVIDIA's URDF converter wrote no physics for %s (its variants: %s)" % (usd, names))
        if not piece.fixed:
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            q, t = piece.start
            xform.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t))
            xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], q[1], q[2], q[3]))
        roots.append(prim)

    scene = UsdPhysics.Scene.Define(stage, SCENE_PATH)
    magnitude = math.sqrt(sum(g * g for g in gravity))
    direction = [g / magnitude for g in gravity] if magnitude > 0 else [0.0, 0.0, -1.0]
    scene.CreateGravityDirectionAttr(Gf.Vec3f(*direction))
    scene.CreateGravityMagnitudeAttr(float(magnitude))
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx_scene.CreateTimeStepsPerSecondAttr(int(round(1.0 / timestep)))
    # The CPU solver: deterministic, and what a run of a few bodies wants.
    physx_scene.CreateEnableGPUDynamicsAttr(False)
    physx_scene.CreateBroadphaseTypeAttr("MBP")
    physx_scene.CreateSolverTypeAttr("TGS")

    if request.get("ground", True) is not False:
        ground = UsdGeom.Plane.Define(stage, GROUND_PATH)
        ground.CreateAxisAttr(UsdGeom.Tokens.z)
        ground.CreateWidthAttr(1000.0)
        ground.CreateLengthAttr(1000.0)
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        bind_material(stage, ground.GetPrim(), urdf_scene.DEFAULT_FRICTION, "/World/partcad_materials/ground")
    return stage, roots


def bind_material(stage, prim, friction, path):
    """A physics material of one coefficient, static and dynamic alike, no restitution, bound to 'prim' and below."""
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(float(friction))
    physics.CreateDynamicFrictionAttr(float(friction))
    physics.CreateRestitutionAttr(0.0)
    physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    # PhysX's own rule, as in SAPIEN: the mean of the two sides.
    physx.CreateFrictionCombineModeAttr("average")
    physx.CreateRestitutionCombineModeAttr("average")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        material, bindingStrength=UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
    )


def find_links(stage, world):
    """URDF link name -> its rigid body prim's path, for every body of the scene."""
    from pxr import UsdPhysics

    found = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() in world.urdf.links:
            found.setdefault(prim.GetName(), str(prim.GetPath()))
    return found


def find_joints(stage, world):
    """URDF joint name -> its USD joint prim, for every joint of the scene."""
    from pxr import UsdPhysics

    found = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint) and prim.GetName() in world.urdf.joints:
            found.setdefault(prim.GetName(), prim)
    return found


def tune(stage, world, links, joints, iterations, warnings):
    """Set what PhysX is told where PartCAD's model says something else than its defaults (see README.md)."""
    from pxr import PhysxSchema, Sdf, UsdPhysics

    position_iterations, velocity_iterations = iterations
    for name, path in links.items():
        prim = stage.GetPrimAtPath(path)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateLinearDampingAttr(0.0)
        body.CreateAngularDampingAttr(0.0)
        body.CreateSleepThresholdAttr(0.0)
        body.CreateStabilizationThresholdAttr(0.0)
        body.CreateSolverPositionIterationCountAttr(position_iterations)
        body.CreateSolverVelocityIterationCountAttr(velocity_iterations)
        body.CreateMaxDepenetrationVelocityAttr(1.0)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation.CreateSolverPositionIterationCountAttr(position_iterations)
            articulation.CreateSolverVelocityIterationCountAttr(velocity_iterations)
            articulation.CreateSleepThresholdAttr(0.0)
            articulation.CreateStabilizationThresholdAttr(0.0)
        link = world.urdf.links[name]
        friction = link.friction if link.friction is not None else urdf_scene.DEFAULT_FRICTION
        bind_material(stage, prim, friction, "/World/partcad_materials/%s" % name.replace("-", "_").replace(".", "_"))
        report = PhysxSchema.PhysxContactReportAPI.Apply(prim)
        report.CreateThresholdAttr(0.0)
    for name, prim in joints.items():
        stated = world.urdf.joints[name]
        if stated.type in ("fixed", "floating"):
            continue
        angular = stated.type in ("revolute", "continuous")
        kind = "angular" if angular else "linear"
        for attribute, value in (
            ("drive:%s:physics:stiffness" % kind, 0.0),
            # URDF's damping is per radian or per metre; USD's angular drive is
            # per degree.
            ("drive:%s:physics:damping" % kind, float(stated.damping or 0.0) * (math.pi / 180.0 if angular else 1.0)),
            ("physxJoint:jointFriction", 0.0),
            ("physxJoint:armature", 0.0),
        ):
            existing = prim.GetAttribute(attribute)
            if not existing:
                existing = prim.CreateAttribute(attribute, Sdf.ValueTypeNames.Float)
            existing.Set(value)
        if stated.friction:
            warnings.append(
                "the joint '%s' states a friction of %g, and PhysX's joint friction is a coefficient of the force the"
                " joint carries rather than a constant: not modelled"
                % (world.mapped.get(name, (name, name))[1], stated.friction)
            )


#
# PhysX's state, through the tensors API
#


def _wxyz(xyzw):
    return (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))


class Model:
    """The scene as PhysX holds it, through the tensors API: every link's view and index, every joint's."""

    def __init__(self, stage, world, links, joints):
        import omni.physics.tensors as tensors
        from pxr import UsdPhysics

        self.world = world
        self.view = tensors.create_simulation_view("numpy")
        self.articulations = []
        # Link -> ("articulation", view index, link index) or ("body", view, index).
        self.where = {}
        # URDF joint -> (articulation view, dof index).
        self.dofs = {}
        in_articulation = set()
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                continue
            # NVIDIA's converter marks the root of every piece an articulation,
            # a lone body's too, which PhysX makes no articulation of: a view
            # that matched none is a body that is not one.
            view = self.view.create_articulation_view(str(prim.GetPath()))
            try:
                if view is None or view.count == 0:
                    continue
            except AttributeError:
                continue
            meta = view.shared_metatype
            self.articulations.append(view)
            for index, name in enumerate(meta.link_names):
                if name in links:
                    self.where[name] = ("articulation", view, index)
                    in_articulation.add(name)
            for index, name in enumerate(meta.dof_names):
                self.dofs[name] = (view, index)
        self.bodies = None
        free = [name for name in links if name not in in_articulation]
        if free:
            self.bodies = self.view.create_rigid_body_view([links[name] for name in free])
            for index, name in enumerate(free):
                self.where[name] = ("body", self.bodies, index)
        self.links = links
        self.joints = joints
        # Every body is a sensor, every body and the ground a filter of each,
        # so that every pair's force is read (see 'contacts').
        names = sorted(links)
        filters = [links[name] for name in names]
        self.filter_names = list(names)
        if stage.GetPrimAtPath(GROUND_PATH):
            filters.append(GROUND_PATH)
            self.filter_names.append(urdf_scene.WORLD)
        self.sensor_names = names
        self.contacts = None
        if names:
            self.contacts = self.view.create_rigid_contact_view(
                [links[name] for name in names], [list(filters) for _ in names], max_contact_data_count=4096
            )

    def restart(self, starts):
        """Put every body back where it started ('starts', see 'starts_of'), at rest.

        What undoes the step that made the views.
        """
        import numpy

        def row(path):
            return starts[path]

        for view in self.articulations:
            indices = numpy.arange(view.count, dtype=numpy.int32)
            root = view.shared_metatype.link_names[0]
            if root in self.links:
                view.set_root_transforms(numpy.array([row(self.links[root])], dtype=numpy.float32), indices)
            view.set_root_velocities(numpy.zeros((view.count, 6), dtype=numpy.float32), indices)
            view.set_dof_velocities(numpy.zeros((view.count, view.max_dofs), dtype=numpy.float32), indices)
        if self.bodies is not None:
            names = [
                name
                for name, (kind, _view, _index) in sorted(self.where.items(), key=lambda item: item[1][2])
                if kind == "body"
            ]
            indices = numpy.arange(self.bodies.count, dtype=numpy.int32)
            self.bodies.set_transforms(
                numpy.array([row(self.links[name]) for name in names], dtype=numpy.float32), indices
            )
            self.bodies.set_velocities(numpy.zeros((self.bodies.count, 6), dtype=numpy.float32), indices)

    def start(self, initial):
        """Set every joint to the value it starts at, radians or metres; nothing moving."""
        import numpy

        for view in self.articulations:
            positions = numpy.array(view.get_dof_positions(), dtype=numpy.float32)
            for name, value in initial.items():
                if name in self.dofs and self.dofs[name][0] is view:
                    positions[0, self.dofs[name][1]] = float(value)
            indices = numpy.arange(view.count, dtype=numpy.int32)
            view.set_dof_positions(positions, indices)
            view.set_dof_velocities(numpy.zeros_like(positions), indices)

    def state(self):
        """Link -> its state: (link frame pose, centre of mass, its velocity, angular velocity, its acceleration,
        angular acceleration, mass), metres, seconds and kilograms, in the world's frame.
        """
        found = {}
        arrays = {}
        for view in self.articulations:
            arrays[id(view)] = (
                view.get_link_transforms(),
                view.get_link_velocities(),
                view.get_link_accelerations(),
                view.get_coms(),
                view.get_masses(),
            )
        if self.bodies is not None:
            arrays[id(self.bodies)] = (
                self.bodies.get_transforms(),
                self.bodies.get_velocities(),
                self.bodies.get_accelerations(),
                self.bodies.get_coms(),
                self.bodies.get_masses(),
            )
        for name, (kind, view, index) in self.where.items():
            transforms, velocities, accelerations, coms, masses = arrays[id(view)]
            if kind == "articulation":
                pose_row, v, a, com_row = (
                    transforms[0][index],
                    velocities[0][index],
                    accelerations[0][index],
                    coms[0][index],
                )
                mass = masses[0][index]
            else:
                pose_row, v, a, com_row, mass = (
                    transforms[index],
                    velocities[index],
                    accelerations[index],
                    coms[index],
                    masses[index],
                )
            pose = (_wxyz(pose_row[3:7]), tuple(float(x) for x in pose_row[0:3]))
            com_local = (_wxyz(com_row[3:7]), tuple(float(x) for x in com_row[0:3]))
            com = urdf_scene.compose(pose, com_local)[1]
            found[name] = (
                pose,
                com,
                tuple(float(x) for x in v[0:3]),
                tuple(float(x) for x in v[3:6]),
                tuple(float(x) for x in a[0:3]),
                tuple(float(x) for x in a[3:6]),
                float(mass if not hasattr(mass, "__len__") else mass[0]),
            )
        return found

    def joint_values(self):
        values = {}
        cache = {}
        for name, (view, index) in self.dofs.items():
            if id(view) not in cache:
                cache[id(view)] = (view.get_dof_positions(), view.get_dof_velocities())
            positions, velocities = cache[id(view)]
            values[name] = (float(positions[0][index]), float(velocities[0][index]))
        return values

    def lift(self, applied_forces):
        """Apply the fluid's lift for the next step: link -> (force, point), world frame."""
        import numpy

        if not applied_forces:
            return
        for view in self.articulations:
            count, links = view.count, view.max_links
            forces = numpy.zeros((count, links, 3), dtype=numpy.float32)
            points = numpy.zeros((count, links, 3), dtype=numpy.float32)
            touched = False
            for name, (force, point) in applied_forces.items():
                kind, where, index = self.where.get(name, (None, None, None))
                if kind == "articulation" and where is view:
                    forces[0, index] = force
                    points[0, index] = point
                    touched = True
            if touched:
                view.apply_forces_and_torques_at_position(
                    forces, None, points, numpy.arange(count, dtype=numpy.int32), True
                )
        if self.bodies is not None:
            count = self.bodies.count
            forces = numpy.zeros((count, 3), dtype=numpy.float32)
            points = numpy.zeros((count, 3), dtype=numpy.float32)
            touched = False
            for name, (force, point) in applied_forces.items():
                kind, where, index = self.where.get(name, (None, None, None))
                if kind == "body":
                    forces[index] = force
                    points[index] = point
                    touched = True
            if touched:
                self.bodies.apply_forces_and_torques_at_position(
                    forces, None, points, numpy.arange(count, dtype=numpy.int32), True
                )


def starts_of(stage, links):
    """Every body's pose in the world as the stage places it: link prim path -> [x, y, z, qx, qy, qz, qw].

    Read before PhysX takes its first step, which writes every body's pose
    back into the stage as it moves it.
    """
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    found = {}
    for path in links.values():
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
        translation = matrix.ExtractTranslation()
        rotation = matrix.ExtractRotationQuat()
        imaginary = rotation.GetImaginary()
        found[path] = [
            translation[0],
            translation[1],
            translation[2],
            imaginary[0],
            imaginary[1],
            imaginary[2],
            rotation.GetReal(),
        ]
    return found


def snapshot(model, simulated, timestep, gravity, buoyancy, applied, loads):
    world = model.world
    state = model.state()
    poses = {urdf_scene.WORLD: urdf_scene.IDENTITY}
    poses.update({name: entry[0] for name, entry in state.items()})
    body_poses, body_twists = {}, {}
    for link, entry in state.items():
        if link not in world.body_of_link:
            continue
        pose, com, v, w = entry[0], entry[1], entry[2], entry[3]
        frame = world.body_pose(link, pose)
        arm = tuple(frame[1][i] - com[i] for i in range(3))
        spin = urdf_scene.cross(w, arm)
        body_poses[world.body(link)] = frame
        body_twists[world.body(link)] = (tuple(v[i] + spin[i] for i in range(3)), w)
    reading = {
        "time": float(simulated),
        "bodies": world.bodies_reading(poses),
        "joints": world.joints_reading(model.joint_values(), body_poses, body_twists),
    }
    if loads:
        for body, said in body_loads(model, state, poses, timestep, gravity, buoyancy, applied).items():
            if body in reading["bodies"]:
                reading["bodies"][body].update(said)
    return reading, poses


def body_loads(model, state, poses, timestep, gravity, buoyancy, applied):
    import numpy

    world = model.world
    loads = {body: [] for body in world.bodies}
    found = {}
    welded = []

    # What each joint passes to the body below it: PhysX's incoming joint
    # force, which the tensors API states in the child's joint frame, about the
    # joint's anchor.
    for view in model.articulations:
        forces = view.get_link_incoming_joint_force()
        meta = view.shared_metatype
        for index, link in enumerate(meta.link_names):
            stated = world.urdf.parent_joint.get(link)
            if stated is None or link not in world.body_of_link or stated.type == "floating" or link not in state:
                continue
            frame = joint_frame(model, stated.name, state[link][0])
            if frame is None:
                continue
            row = forces[0][index]
            force = urdf_scene.rotate(frame[0], [float(v) for v in row[0:3]])
            torque = urdf_scene.rotate(frame[0], [float(v) for v in row[3:6]])
            child = world.body(link)
            parent = world.body(stated.parent)
            if stated.type == "fixed" and stated.parent == urdf_scene.WORLD and index == 0:
                # The root of an articulation welded to the world: PhysX's weld
                # is its fixed base, and it reports no incoming force for it.
                # Stated below as what holds everything else on the body.
                welded.append(link)
                continue
            if stated.type == "fixed":
                at = world.body_pose(link, state[link][0])[1]
                torque = urdf_scene.moved(torque, force, frame[1], at)
                kind, extra = "fixed", {}
            else:
                at = frame[1]
                kind = "joint"
                extra = {"joint": world.mapped.get(stated.name, (stated.name, stated.name))[1]}
            loads[child].append(urdf_scene.load(kind, parent, at, force, torque, **extra))
            if parent in loads:
                loads[parent].append(
                    urdf_scene.load(kind, child, at, tuple(-v for v in force), tuple(-v for v in torque), **extra)
                )

    # Every contact with another body or the ground, added up per pair: the
    # normal and the friction force on the sensor from the filter, at the
    # force-weighted centre of the normal contact points.
    if model.contacts is not None:
        normal = numpy.asarray(model.contacts.get_normal_contact_force_matrix(timestep))
        friction = numpy.asarray(model.contacts.get_friction_contact_force_matrix(timestep))
        magnitudes, points, normals, _separations, counts, starts = (
            numpy.asarray(part) for part in model.contacts.get_normal_contact_data(timestep)
        )
        f_forces, f_points, f_counts, f_starts = (
            numpy.asarray(part) for part in model.contacts.get_friction_contact_data(timestep)
        )
        for i, sensor in enumerate(model.sensor_names):
            body = world.body(sensor)
            if body not in loads:
                continue
            for j, other_link in enumerate(model.filter_names):
                if other_link == sensor:
                    continue
                force = normal[i, j] + friction[i, j]
                if not numpy.any(force):
                    continue
                count, start = int(counts[i, j]), int(starts[i, j])
                pushes = magnitudes[start : start + count].reshape(-1, 1) * normals[start : start + count].reshape(
                    -1, 3
                )
                where = points[start : start + count].reshape(-1, 3)
                f_count, f_start = int(f_counts[i, j]), int(f_starts[i, j])
                rubs = f_forces[f_start : f_start + f_count].reshape(-1, 3)
                rubbed = f_points[f_start : f_start + f_count].reshape(-1, 3)
                weights = numpy.linalg.norm(pushes, axis=1) if count else numpy.zeros(0)
                if count and weights.sum() > 0:
                    at = (weights[:, None] * where).sum(axis=0) / weights.sum()
                else:
                    at = numpy.array(state[sensor][1])
                # The moment of every point's force about where they are added
                # up, the normal ones at their points and the friction ones at
                # their anchors -- what is left over beside the force.
                moment = numpy.cross(where - at, pushes).sum(axis=0) + numpy.cross(rubbed - at, rubs).sum(axis=0)
                other = urdf_scene.WORLD if other_link == urdf_scene.WORLD else world.body(other_link)
                loads[body].append(urdf_scene.load("contact", other, at, force, moment, contacts=count))

    for body, entry in world.bodies.items():
        link = entry["link"]
        if link not in state:
            continue
        pose, com, v, w, a, alpha, mass = state[link]
        loads[body].append(urdf_scene.load("gravity", body, com, tuple(mass * g for g in gravity), (0.0, 0.0, 0.0)))
        if body in applied:
            force, _where = applied[body]
            lifted = buoyancy.of(body, world.body_pose(link, pose))
            point = lifted[1] if lifted is not None else _where
            loads[body].append(urdf_scene.load("buoyancy", body, point, force, (0.0, 0.0, 0.0)))
        stated = world.urdf.parent_joint.get(link)
        if stated is not None and stated.parent == urdf_scene.WORLD and stated.type == "fixed":
            a = alpha = (0.0, 0.0, 0.0)
        if link in welded:
            # A body welded to the world does not move, so its weld holds
            # against everything else on it: the force and the moment, about
            # its frame, that make the rest add up to nought.
            at = world.body_pose(link, pose)[1]
            force = [-sum(entry["force"][i] for entry in loads[body]) for i in range(3)]
            torque = [0.0, 0.0, 0.0]
            for entry in loads[body]:
                moment = urdf_scene.moved(
                    entry["torque"], entry["force"], [v / urdf_scene.MM_PER_M for v in entry["at"]], at
                )
                torque = [torque[i] - moment[i] for i in range(3)]
            loads[body].insert(0, urdf_scene.load("fixed", urdf_scene.WORLD, at, force, torque, balance=True))
        found[body] = urdf_scene.body_reading(mass, com, a, w, alpha, loads[body])
    return found


def joint_frame(model, joint_name, child_pose):
    """The child's joint frame in the world: the child link's pose times the joint's 'localPos1'/'localRot1'."""
    prim = model.joints.get(joint_name)
    if prim is None:
        return None
    position = prim.GetAttribute("physics:localPos1").Get()
    rotation = prim.GetAttribute("physics:localRot1").Get()
    if position is None or rotation is None:
        return child_pose
    imaginary = rotation.GetImaginary()
    local = (
        (float(rotation.GetReal()), float(imaginary[0]), float(imaginary[1]), float(imaginary[2])),
        (float(position[0]), float(position[1]), float(position[2])),
    )
    return urdf_scene.compose(child_pose, local)


#
# The run
#


def run(request, directory, started):
    world = urdf_scene.Scene(request["scene_file"])
    duration, timestep, planned, samples = urdf_scene.run_parameters(request, request["_default_timestep"])
    gravity, gravity_from = urdf_scene.gravity_of(request)
    medium = urdf_scene.medium_of(request)
    iterations = tuple(request["_iterations"])
    warnings, notes = [], []

    converted = import_pieces(world, directory, warnings)
    stage, _roots = build_stage(world, converted, request, gravity, timestep)
    links = find_links(stage, world)
    joints = find_joints(stage, world)
    tune(stage, world, links, joints, iterations, warnings)

    from omni.physx import get_physx_interface, get_physx_simulation_interface

    import omni.usd

    starts = starts_of(stage, links)
    simulation = get_physx_simulation_interface()
    simulation.attach_stage(omni.usd.get_context().get_stage_id())
    get_physx_interface().force_load_physics_from_usd()
    # PhysX parses the stage on its first step, and only then can the views be
    # asked for. A step of no length would do it and move nothing -- but
    # PhysX pushes apart what touches at the overlap divided by the step, so a
    # block set down on another, touching to the last bit, was thrown off it
    # at a metre a second. So the step is a real one, and everything is put
    # back where the stage says it starts, at rest, afterwards.
    simulation.simulate(timestep, 0.0)
    simulation.fetch_results()
    model = Model(stage, world, links, joints)
    model.restart(starts)
    model.start(world.initial_positions())

    buoyancy = urdf_scene.Buoyancy(world, medium, gravity)
    if medium:
        warnings.append(
            "PhysX models no fluid: the fluid's lift on each body is applied at its centre of buoyancy, and its drag"
            " is not modelled, so nothing damps a body moving in it"
        )
        if buoyancy.missing:
            warnings.append(
                "PartCAD could not say what %s displaces, so the fluid lifts none of it"
                % ", ".join(sorted(buoyancy.missing))
            )

    def lift():
        applied = {}
        if not buoyancy:
            return applied
        state = model.state()
        for body, entry in world.bodies.items():
            link = entry["link"]
            if link not in state:
                continue
            found = buoyancy.of(body, world.body_pose(link, state[link][0]))
            if found is not None:
                applied[body] = found
        model.lift({world.link(body): value for body, value in applied.items()})
        return applied

    loads = request.get("loads", True) is not False
    simulated = 0.0
    applied = lift()
    before, poses = snapshot(model, simulated, timestep, gravity, buoyancy, applied, False)
    before_loads = None
    pictures = request.get("snapshot")
    looks = {}
    look = None
    if pictures or request.get("video"):
        try:
            look = urdf_scene.Look(world)
        except Exception as e:  # pylint: disable=broad-except
            warnings.append("the scene could not be read for the pictures: %s: %s" % (type(e).__name__, e))
    if pictures:
        looks["before"] = urdf_scene.look(world, poses, warnings, look)
    film = urdf_scene.Film(world, request["video"], duration, warnings) if request.get("video") else None
    if film is not None:
        film.watch(simulated, poses)

    def link_poses():
        found = {urdf_scene.WORLD: urdf_scene.IDENTITY}
        found.update({name: entry[0] for name, entry in model.state().items()})
        return found

    # The poses a PartCAD that draws the run itself asks for instead of
    # pictures, frame by frame as PhysX steps ('urdf_scene.Feed').
    grounded = request.get("ground", True) is not False
    poses_feed = urdf_scene.Feed(world, request, timestep, gravity, duration, grounded)
    poses_feed.watch(simulated, poses, model.joint_values)

    trace = []
    interval = duration / (samples + 1) if samples > 0 else None
    next_sample = interval
    guard = urdf_scene.Guard(request, planned, "Isaac Sim (PhysX)", started)
    steps = 0
    while steps < planned:
        if steps:
            applied = lift()
        simulation.simulate(timestep, simulated)
        simulation.fetch_results()
        steps += 1
        simulated = steps * timestep
        if loads and before_loads is None:
            before_loads = body_loads(model, model.state(), None, timestep, gravity, buoyancy, applied)
        broken = next(
            (
                name
                for name, entry in model.state().items()
                if not all(urdf_scene.finite(values) for values in (entry[0][0], entry[0][1], entry[2], entry[3]))
            ),
            None,
        )
        if broken is not None:
            raise urdf_scene.Diverged(
                "Isaac Sim's simulation diverged at t = %g s: the state of '%s' is not a finite number. A smaller"
                " 'timestep' and a mass or an inertia that is not near zero are the usual remedies"
                % (simulated - timestep, world.body(broken))
            )
        guard.check(steps, simulated, duration)
        if film is not None:
            film.watch(simulated, link_poses)
        poses_feed.watch(simulated, link_poses, model.joint_values)
        if next_sample is not None and simulated >= next_sample - urdf_scene.FRAME_SLACK and len(trace) < samples:
            trace.append(snapshot(model, simulated, timestep, gravity, buoyancy, applied, loads)[0])
            next_sample += interval

    if loads and before_loads:
        for body, said in before_loads.items():
            if body in before["bodies"]:
                before["bodies"][body].update(said)
    after, poses = snapshot(model, simulated, timestep, gravity, buoyancy, applied, loads)
    if pictures:
        looks["after"] = urdf_scene.look(world, poses, warnings, look)

    result = {
        "success": True,
        "before": before,
        "after": after,
        "simulator": "isaacsim",
        "engine": "physx",
        "duration": duration,
        "timestep": timestep,
        "steps": steps,
        "solver": {"position_iterations": iterations[0], "velocity_iterations": iterations[1]},
        "gravity": [float(v) for v in gravity],
        "units": "mm",
    }
    try:
        from importlib import metadata

        result["version"] = metadata.version("isaacsim")
    except Exception:  # pylint: disable=broad-except
        result["version"] = None
    notes.append("gravity %s m/s^2, from %s" % ([round(v, 6) for v in gravity], gravity_from))
    if medium:
        result["medium"] = {key: medium.get(key) for key in ("material", "density", "viscosity") if key in medium}
    if trace:
        result["samples"] = trace
    if loads and world.parts:
        result["parts"] = world.parts
    drawn = urdf_scene.take_snapshots(directory, pictures, looks, warnings)
    if drawn:
        result["snapshots"] = drawn
    if film is not None:
        recorded = film.record(directory, guard.deadline, warnings)
        if recorded:
            result["video"] = recorded
    if poses_feed.problem:
        warnings.append(poses_feed.problem)
    if warnings:
        result["warnings"] = warnings
    if notes:
        result["notes"] = notes
    return result


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
