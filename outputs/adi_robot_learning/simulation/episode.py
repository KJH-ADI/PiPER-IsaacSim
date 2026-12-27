"""PhysX episode for the ADI PiPER scene. No object attachment or post-reset pose writes."""

import json
import numpy as np
import omni.usd
from scipy.spatial.transform import Rotation
from isaacsim.core.api import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction

from .gripper_geometry import GripperGeometry
from .run import Halt, atomic
from .scene import build, WALL, INNER, RIM
from .select_grasp import select
from .sim_ik import IK
from .smooth_motion import plan
from .vision import View

DT = 1 / 120


def blend(t):
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def run(app, cfg, out, result, status):
    status("build")
    scene, manifest = build(out, cfg)
    atomic(out / "manifest.json", manifest)
    omni.usd.get_context().open_stage(str(scene))
    for _ in range(20):
        app.update()
    stage = omni.usd.get_context().get_stage()
    ik = IK(stage)
    geom = GripperGeometry(stage, ik)
    x, y = cfg["cube_x"], cfg["cube_y"]
    box = np.array([cfg["tray_x"], cfg["tray_y"]])
    side, opened = cfg["size"], cfg["width"]
    status("init")
    if cfg["mode"] == "pick":
        if side + 0.004 > opened:
            raise Halt("cube_too_wide")
        try:
            rotation, q, height, details = select(
                ik,
                stage,
                dict(block_xy=[x, y], box_xy=box, yaw_deg=cfg["yaw"], width=opened),
            )
        except ValueError as exc:
            raise Halt(str(exc)) from exc
        result["grasp"] = details
    else:
        q = np.deg2rad([-30.0, 84.0, -64.0, 12.0, 57.0, -35.0])

    world = World(stage_units_in_meters=1, physics_dt=DT, rendering_dt=DT)
    robot = world.scene.add(Robot(prim_path="/World/Piper", name="piper"))
    cube = world.scene.add(SingleRigidPrim(prim_path="/World/Block", name="block"))
    world.reset()
    arm = [robot.dof_names.index(f"joint{i}") for i in range(1, 7)]
    jaw = [robot.dof_names.index(f"joint{i}") for i in [7, 8]]
    result.update(
        joint_names=robot.dof_names,
        physics_hz=120,
        max_z=0.0,
        max_tracking_error_deg=0.0,
        mode=cfg["mode"],
    )
    if robot.num_dof != 8:
        raise Halt("robot_dof_mismatch")

    def command(joints, width, velocity):
        target = np.zeros(8)
        target[arm], target[jaw] = joints, [width / 2, -width / 2]
        vel = np.zeros(8)
        vel[arm] = velocity
        robot.apply_action(
            ArticulationAction(joint_positions=target, joint_velocities=vel)
        )
        return target

    robot.set_joint_positions(command(q, opened, 0.0))  # Only reset initialisation
    from isaacsim.core.utils.viewports import set_camera_view

    set_camera_view(eye=np.array([0.9, -0.85, 0.65]), target=np.array([0.25, 0, 0.15]))
    view = View(stage, out, ik)
    manifest["wrist"] = view.profile
    atomic(out / "manifest.json", manifest)
    width = opened

    def read():
        actual = robot.get_joint_positions()
        pos, quat = cube.get_world_pose()
        if not np.all(np.isfinite(np.r_[actual, pos, quat])):
            raise Halt("nonfinite_state")
        result.update(
            joints_deg=np.rad2deg(actual[arm]).tolist(),
            gap_mm=float(np.diff(actual[jaw])[0] * -1000),
            cube_position_m=pos.tolist(),
            duration_s=float(world.current_time),
            max_z=max(result["max_z"], float(pos[2])),
        )
        return actual, pos

    def snap(phase):
        actual, pos = read()
        view.capture(world, actual[arm], phase)
        view.frames[-1].update(gap_mm=result["gap_mm"], cube_position_m=pos.tolist())
        result.update(
            frames=len(view.frames), depth_fraction=view.frames[-1]["depth_fraction"]
        )
        atomic(out / "frames.json", view.frames)
        status(phase)

    with (out / "trajectory.jsonl").open("w") as log:

        def tick(phase, target, gap, velocity=0.0):
            if (out / "STOP").exists():
                raise Halt("stopped")
            cmd = command(target, gap, velocity)
            world.step(render=world.current_time_step_index % 4 == 0)
            actual, pos = read()
            err = float(np.rad2deg(np.max(np.abs(actual[arm] - target))))
            result["max_tracking_error_deg"] = max(
                result["max_tracking_error_deg"], err
            )
            log.write(
                json.dumps(
                    dict(
                        time_s=result["duration_s"],
                        phase=phase,
                        actual=actual.tolist(),
                        target=cmd.tolist(),
                        cube_m=pos.tolist(),
                    )
                )
                + "\n"
            )
            if pos[2] < -0.02:
                raise Halt("fell_off_table")

        def hold(phase, n):
            for _ in range(n):
                tick(phase, q, width)
            log.flush()

        hold("settle", 120)
        snap("ready")
        anchor = np.array(result["cube_position_m"])
        if (
            np.linalg.norm(anchor[:2] - [x, y]) > 0.004
            or abs(anchor[2] - side / 2) > 0.003
        ):
            raise Halt("unstable_cube_reset")
        if cfg["mode"] == "scene":
            start = q.copy()
            actual0 = robot.get_joint_positions()[arm]
            initial_gap = result["gap_mm"]
            for phase, goal, new_width in [
                (
                    "close",
                    start + np.deg2rad([6.0, 4.0, -3.0, 4.0, -4.0, 6.0]),
                    opened * 0.33,
                ),
                ("open", start, opened),
            ]:
                origin, w0 = q.copy(), width
                for i in range(120):
                    amount = blend((i + 1) / 120)
                    new_q = origin + amount * (goal - origin)
                    width = w0 + amount * (new_width - w0)
                    tick(phase, new_q, width, (new_q - q) / DT)
                    q = new_q
                hold(phase, 60)
                snap(phase)
                if phase == "close":
                    delta = np.rad2deg(robot.get_joint_positions()[arm] - actual0)
                    result.update(
                        joint_change_deg=delta.tolist(), closed_gap_mm=result["gap_mm"]
                    )
            drift = float(np.linalg.norm(np.array(result["cube_position_m"]) - anchor))
            result.update(rest_drift_mm=1000 * drift, initial_gap_mm=initial_gap)
            if (
                max(abs(delta - [6, 4, -3, 4, -4, 6])) > 1
                or drift > 0.002
                or abs(result["closed_gap_mm"] - opened * 330) > 2
                or abs(result["gap_mm"] - opened * 1000) > 2
            ):
                raise Halt("joint_gripper_or_stability_check")
            result.update(success=True, phase="scene_verified")
            return

        # Known-state benchmark. Replan the release from measured simulation state.
        current = np.array([x, y, height])
        result["motion"] = []
        result["min_finger_z_m"] = float(height)
        offsets = (
            np.array(
                [[i, j, k] for i in [-1, 1] for j in [-1, 1] for k in [-1, 1]],
                dtype=float,
            )
            * side
            / 2
        )

        def corners():
            p, wxyz = cube.get_world_pose()
            r = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
            return offsets @ r.T + p

        def move(phase, point, new_width, duration):
            nonlocal q, current, width
            status(phase)
            try:
                path, info = plan(ik, current, point, q, rotation, duration)
            except ValueError as exc:
                raise Halt("ik_path_failure") from exc
            result["motion"].append(dict(phase=phase, **info))
            w0 = width
            for i, target in enumerate(path):
                width = w0 + blend((i + 1) / len(path)) * (new_width - w0)
                tick(phase, target, width, (target - q) / DT)
                q = target
                if i % 6 == 0:
                    actual = robot.get_joint_positions()
                    z = float(geom.vertices(actual[arm], actual[jaw])[:, 2].min())
                    result["min_finger_z_m"] = min(z, result["min_finger_z_m"])
                    if z < 0:
                        raise Halt("table_crossing")
                    if phase in ("transfer", "align") and corners()[:, 2].min() < RIM:
                        result["drop"] = True
                        raise Halt("lost_carry_clearance")
            current = np.array(point)
            snap(phase)
            log.flush()

        closed = max(0.008, side - 0.014)
        move("descend", [x, y, 0.016], opened, 1.8)
        move("grasp", current, closed, 0.8)
        result["grasp_gap_mm"] = result["gap_mm"]
        move("lift", [x, y, height], closed, 1.6)
        hold("lift_hold", 36)
        result["lift_height_m"] = float(cube.get_world_pose()[0][2] - anchor[2])
        if result["lift_height_m"] < 0.07:
            raise Halt("lift_failed")
        result["lift_success"] = True
        if corners()[:, 2].min() < RIM + 0.005:
            raise Halt("insufficient_carry_clearance")
        move("transfer", [*box, height], closed, 2.2)
        xy_error = box - cube.get_world_pose()[0][:2]
        dz = RIM + 0.02 - corners()[:, 2].min()
        move("align", current + [*xy_error, dz], closed, 1.0)
        hold("release_hold", 36)
        actual = robot.get_joint_positions()
        bottom = float(geom.vertices(actual[arm], actual[jaw])[:, 2].min())
        clearance = float(corners()[:, 2].min() - RIM)
        margin = float((np.array(INNER[:2]) / 2 - np.abs(corners()[:, :2] - box)).min())
        result.update(rim_clearance_mm=1000 * clearance, margin_mm=1000 * margin)
        if min(clearance, bottom - RIM) < 0.005 or margin < 0.003:
            raise Halt("unsafe_release_geometry")
        move("release", current, opened, 0.7)
        move("retract", [*current[:2], max(height, float(current[2]))], opened, 1.0)
        stable = 0
        for _ in range(240):
            tick("settle_in_tray", q, width)
            vertices = corners()
            inside = bool(
                np.all(np.abs(vertices[:, :2] - box) < np.array(INNER[:2]) / 2)
                and abs(vertices[:, 2].min() - WALL) < 0.003
                and vertices[:, 2].max() < RIM + 0.002
            )
            speed = float(np.linalg.norm(cube.get_linear_velocity()))
            angular = float(np.linalg.norm(cube.get_angular_velocity()))
            released = result["gap_mm"] > 1000 * (side + 0.002)
            stable = (
                stable + 1
                if inside and released and speed < 0.02 and angular < 0.4
                else 0
            )
        snap("placed")
        result.update(
            inside_tray=inside,
            final_speed_m_s=speed,
            stable_s=stable * DT,
            no_attachment=True,
            control="scripted_ik_privileged",
        )
        if stable < 120:
            raise Halt("placement_unstable_or_outside")
        result.update(success=True, phase="pick_verified")
