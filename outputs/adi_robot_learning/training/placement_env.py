"""Parallel single-cube pick and place with action-driven waypoints and full contacts."""

import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics
import isaaclab.sim as sim
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from simulation.sim_ik import IK
from simulation.batch_ik import BatchIK
from simulation.scene import ASSET
from evaluation.placement import (
    judge,
    PHASES,
    HZ,
    LENGTH,
    TICKS,
    INNER_X,
    INNER_Y,
    WALL,
    RIM,
    TRAY_X,
    TRAY_Y,
)
from .lift import PiperLift, LiftCfg

XYZ = (0.30, -0.13, 0.020)
OBS = 14
FLOOR = "TrayFloor"
WALLS = ("TrayXm", "TrayXp", "TrayYm", "TrayYp")
FIXTURES = ("Table", FLOOR, *WALLS)


def prepare(folder):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    robot = stage.DefinePrim("/World/Piper", "Xform")
    robot.GetReferences().AddReference(str(ASSET), "/World/piper_camera")
    stage.SetDefaultPrim(robot)
    ik = BatchIK(IK(stage))
    for i in (7, 8):
        j = stage.GetPrimAtPath(f"/World/Piper/joints/joint{i}")
        UsdPhysics.DriveAPI.Get(j, "linear").CreateTargetPositionAttr(
            0.035 if i == 7 else -0.035
        )
    asset = folder / "arm.usda"
    stage.GetRootLayer().Export(str(asset))
    return ik, asset


class PiperPlace(PiperLift):
    def __init__(self, folder, n, seed):
        self.version = "piper-place-v3"
        self.solver, self.asset = prepare(folder)
        cfg = LiftCfg()
        cfg.seed = seed
        cfg.scene.num_envs = n
        cfg.action_space = 3
        cfg.observation_space = OBS
        cfg.episode_length_s = LENGTH / HZ
        self.initial = np.r_[self.solver.neutral, 0.035, -0.035]
        DirectRLEnv.__init__(self, cfg)
        if list(self.robot.joint_names) != [f"joint{i}" for i in range(1, 9)]:
            raise RuntimeError("PiPER joint order mismatch")
        self.initial_q = torch.tensor(
            self.initial, device=self.device, dtype=torch.float32
        ).repeat(n, 1)
        self.cmd = self.initial_q.clone()
        self.dy = torch.zeros(n, device=self.device)
        self.spawns = torch.zeros(n, 3, device=self.device)
        self.zero = self.dy.clone()
        self.stage_no = 0
        self.trace = torch.empty(LENGTH + 1, n, 15, device=self.device)
        self.loads = torch.empty(LENGTH + 1, n, 5, device=self.device)
        self.velocity = torch.empty(LENGTH + 1, n, 6, device=self.device)
        self.stats = None

    def _fixture_properties(self):
        return sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True)

    def _extra_scene(self):
        w, d, t = INNER_X, INNER_Y, WALL
        height = RIM - t

        def box(name, size, x, y, z):
            shape = sim.CuboidCfg(
                size=size,
                rigid_props=self._fixture_properties(),
                collision_props=sim.CollisionPropertiesCfg(
                    contact_offset=0.001, rest_offset=0.0
                ),
            )
            shape.func(f"/World/envs/env_0/{name}", shape, translation=(x, y, z))

        box(FLOOR, (w + 2 * t, d + 2 * t, t), TRAY_X, TRAY_Y, t / 2)
        for i, sign in enumerate((-1, 1)):
            box(
                WALLS[i],
                (t, d + 2 * t, height),
                TRAY_X + sign * (w + t) / 2,
                TRAY_Y,
                t + height / 2,
            )
            box(
                WALLS[i + 2],
                (w, t, height),
                TRAY_X,
                TRAY_Y + sign * (d + t) / 2,
                t + height / 2,
            )
        self.arm_sensor = ContactSensor(
            ContactSensorCfg(prim_path="/World/envs/env_.*/Piper/link[1-6]")
        )
        self.scene.sensors["arm_contacts"] = self.arm_sensor

    def _contact_filters(self):
        return [f"/World/envs/env_.*/{key}" for key in ("Block", *FIXTURES)]

    def _place_block(self, pose, env_ids):
        s = self.spawns[env_ids]
        pose[:, :2] += s[:, :2]
        pose[:, 3:5] = 0
        pose[:, 5] = torch.sin(0.5 * s[:, 2])
        pose[:, 6] = torch.cos(0.5 * s[:, 2])

    def _get_observations(self):
        p = self._position()
        q = self.robot.data.joint_pos.torch
        quat = self.block.data.root_quat_w.torch
        x, y, z, w = quat.unbind(1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return {
            "policy": torch.cat(
                [
                    torch.stack(
                        [
                            (p[:, 0] - 0.30) / 0.040,
                            (p[:, 1] + 0.13) / 0.045,
                            yaw / np.deg2rad(40.0),
                            (p[:, 2] - 0.02) / 0.12,
                            (q[:, 6] - q[:, 7]) / 0.07,
                            (self.cmd[:, 6] - self.cmd[:, 7]) / 0.07,
                            (p[:, 1] - 0.13) / 0.26,
                            self.zero + self.stage_no / (len(PHASES) - 1),
                        ],
                        dim=1,
                    ),
                    q[:, :6] / 2,
                ],
                dim=1,
            )
        }

    def _arm_target(self, x, y, z, yaw):
        target = torch.stack((x, y, z, yaw), 1)
        sol = self.solver.solve(target.cpu().numpy())
        return torch.as_tensor(sol, dtype=torch.float32, device=self.device)

    def _pre_physics_step(self, actions):
        self.k = 0
        i = self.stage_no
        a = actions.clamp(-1, 1)
        if i in (4, 6, 7):
            return
        target = self.cmd.clone()
        steps = 1
        if i == 0:
            self.x = 0.30 + 0.055 * a[:, 0]
            self.y = -0.13 + 0.060 * a[:, 1]
            self.yaw = np.deg2rad(48.0) * a[:, 2]
            target[:, :6] = self._arm_target(
                self.x, self.y, self.zero + 0.065, self.yaw
            )
        elif i == 1:
            target[:, :6] = self._arm_target(
                self.x, self.y, self.zero + 0.016, self.yaw
            )
        elif i == 2:
            self.squeeze = 0.043 - 0.025 * a[:, 0]
            target[:, 6] = self.squeeze / 2
            target[:, 7] = -target[:, 6]
        elif i == 3:
            self.height = 0.101 + 0.055 * a[:, 0]
            target[:, :6] = self._arm_target(self.x, self.y, self.height, self.zero)
            steps = 2
        elif i == 5:
            self.gx = 0.30 + 0.060 * a[:, 0]
            self.gy = 0.015 + 0.175 * a[:, 1]
            target[:, :6] = self._arm_target(self.gx, self.gy, self.height, self.zero)
            steps = 3
        elif i == 8:
            if self.version == "piper-place-v3":
                self.low = 0.047 - 0.019 * a[:, 0]
            elif self.version == "piper-place-v2":
                self.low = 0.045 - 0.021 * a[:, 0]
            else:
                self.low = 0.074 - 0.038 * a[:, 0]
            target[:, :6] = self._arm_target(self.gx, self.gy, self.low, self.zero)
        elif i == 9:
            # Limit the outer envelope of two fingertips inside the tray.
            if self.version == "piper-place-v3":
                self.opening = 0.038 + 0.021 * a[:, 0]
            else:
                self.opening = 0.045 + 0.031 * a[:, 0]
            target[:, 6] = self.opening / 2
            target[:, 7] = -target[:, 6]
        elif i == 10:
            target[:, :6] = self._arm_target(
                self.gx, self.gy, self.zero + 0.145, self.zero
            )
        self.start = self.cmd.clone()
        self.delta = target - self.start
        self.start_i = i
        self.ticks = steps * TICKS - 7

    def _capture(self, k):
        self.trace[k] = torch.cat(
            (
                self.robot.data.joint_pos.torch,
                self._position(),
                self.block.data.root_quat_w.torch,
            ),
            1,
        )
        self.velocity[k] = torch.cat(
            (
                self.block.data.root_lin_vel_w.torch,
                self.block.data.root_ang_vel_w.torch,
            ),
            1,
        )
        forces = torch.stack(
            [
                sensor.data.force_matrix_w.torch.reshape(self.num_envs, 7, 3)
                for sensor in self.fingers
            ],
            1,
        )
        total = torch.stack(
            [
                sensor.data.net_forces_w.torch.reshape(self.num_envs, 3)
                for sensor in self.fingers
            ],
            1,
        )
        residual = (forces.sum(2) - total).norm(dim=2).amax(1)
        f = forces.norm(dim=3)
        arm = self.arm_sensor.data.net_forces_w.torch.norm(dim=-1).amax(1)
        self.loads[k] = torch.stack(
            (
                f[:, 0, 0],
                f[:, 1, 0],
                f[:, :, 1].amax(1),
                f[:, :, 2:].amax((1, 2)),
                torch.maximum(arm, residual),
            ),
            1,
        )

    def _apply_action(self):
        self._capture(self.stage_no * TICKS + self.k)
        self.k += 1
        t = min(1.0, ((self.stage_no - self.start_i) * TICKS + self.k) / self.ticks)
        s = t**3 * (10 + t * (-15 + 6 * t))
        self.cmd = self.start + s * self.delta
        self.robot.set_joint_position_target_index(target=self.cmd)
        self.robot.set_joint_velocity_target_index(
            target=self.delta * (30 * t * t * (1 - t) ** 2 * HZ / self.ticks)
        )

    def _get_dones(self):
        term = torch.full_like(
            self.episode_length_buf, self.stage_no == len(PHASES) - 1, dtype=torch.bool
        )
        return term, torch.zeros_like(term)

    def _get_rewards(self):
        self.stage_no += 1
        if self.stage_no == len(PHASES):
            self._capture(LENGTH)
            self.stats = judge(self.trace, self.velocity, self.loads, self.version)
            return self.stats["success"].float()
        return self.zero
