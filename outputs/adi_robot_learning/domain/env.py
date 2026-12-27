"""Lane-specific USD colliders and per-episode PhysX property writes, in SI units."""

import numpy as np
import torch
import warp as wp
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, Gf, UsdPhysics
from training.placement_env import PiperPlace
from .fixtures import parts
from .cases import VERSION, rgb, COLS, PALETTE
from .criteria import CLOSE, UP, LOW, gate, judge
from evaluation.placement import HZ, TICKS, LENGTH, PHASES


class VariablePlace(PiperPlace):
    def __init__(self, folder, initial_data, seed):
        self.bank = initial_data[:, :4].copy()
        self._colors = []
        self._palette = [Gf.Vec3f(*rgb(i)) for i in range(len(PALETTE))]
        super().__init__(folder, len(initial_data), seed)
        self.version = VERSION
        self.original_wrist = self.solver.wrist.copy()
        # Move from -20 to -15 degrees. More upright without violating joint limits.
        self.upright = (
            Rotation.from_euler("y", 5.0, degrees=True).as_matrix()
            @ self.original_wrist
        )
        view = self.block.root_view
        mass = wp.to_torch(view.get_masses()).reshape(-1).cpu().numpy().copy()
        inertia = wp.to_torch(view.get_inertias()).reshape(-1, 9).cpu().numpy().copy()
        side = np.sqrt(6 * inertia[:, 0] / mass)
        print("initial inertia-derived sides", side[:10], "expected", self.bank[:10, 0])
        if not np.allclose(side, self.bank[:, 0], atol=0.00002):
            raise RuntimeError("PhysX shape replication or indexing mismatch")
        self.initial_side = side
        self.verify_shapes(folder)
        self.configure(initial_data)

    def _setup_scene(self):
        # The beta cloner registers a homogeneous PhysX replicator even if the
        # assets differ. Disable that callback before the parent's USD clone.
        self.scene.cfg.replicate_physics = False
        self.scene.cloner_cfg.physics_clone_fn = None
        super()._setup_scene()
        stage = self.scene.stage
        for i, (lane, row) in enumerate(zip(self.scene.env_prim_paths, self.bank)):
            colors = []
            for name, dims, center in parts(row):
                body = stage.GetPrimAtPath(lane + "/" + name)
                mesh = UsdGeom.Cube(
                    stage.GetPrimAtPath(lane + "/" + name + "/geometry/mesh")
                )
                if not mesh:
                    raise ValueError("expected a cuboid collider")
                size = min(dims)
                mesh.GetSizeAttr().Set(size)
                mesh.GetPrim().GetAttribute("xformOp:scale").Set(
                    tuple(d / size for d in dims)
                )
                if center is not None:
                    body.GetAttribute("xformOp:translate").Set(center)
                colors.append(mesh.CreateDisplayColorAttr())
            self._colors.append(colors)

    def verify_shapes(self, folder):
        """Verify resolved per-lane collision geometry, including inherited USD attributes."""
        dims = []
        for lane, row in zip(self.scene.env_prim_paths, self.bank):
            measured = []
            for name, size, center in parts(row):
                body = self.scene.stage.GetPrimAtPath(lane + "/" + name)
                mesh = body.GetChild("geometry").GetChild("mesh")
                length = (
                    np.asarray(mesh.GetAttribute("xformOp:scale").Get())
                    * mesh.GetAttribute("size").Get()
                )
                if not mesh.HasAPI(UsdPhysics.CollisionAPI) or not np.allclose(
                    length, size, atol=1e-7
                ):
                    raise RuntimeError("collider geometry mismatch")
                pos = np.asarray(body.GetAttribute("xformOp:translate").Get())
                if center is not None and not np.allclose(pos, center, atol=1e-7):
                    raise RuntimeError("rim center mismatch")
                measured.append([*length, *pos])
            dims.append(measured)
        np.savez_compressed(
            folder / "colliders.npz",
            truth=self.bank,
            resolved=np.array(dims),
            physics_side=self.initial_side,
        )

    def configure(self, rows):
        n = self.num_envs
        if rows.shape != (n, len(COLS)) or not np.array_equal(rows[:, :4], self.bank):
            raise RuntimeError("cannot change colliders during a physics session")
        self.trials = rows.copy()
        self.shape = torch.tensor(rows[:, :4].copy(), device=self.device)
        self.spawns = torch.tensor(rows[:, 4:7].copy(), device=self.device)
        # Use explicit CPU arrays for PhysX parameter writes. The beta GPU ->
        # pinned CPU path can leave lane 0 at the preceding episode's mass.
        view = self.block.root_view
        ids = torch.arange(n, dtype=torch.int32)
        index = wp.from_torch(ids, dtype=wp.int32)
        m = torch.from_numpy(rows[:, 7].copy()).reshape(n, 1)
        inertia = (
            torch.from_numpy(rows[:, 0].copy()).square()[:, None] * m / 6
        ) * torch.eye(3).reshape(1, 9)
        view.set_masses(wp.from_torch(m, dtype=wp.float32), index)
        view.set_inertias(wp.from_torch(inertia.flatten(), dtype=wp.float32), index)
        self.block.data.body_mass.torch.copy_(m)
        self.block.data.body_inertia.torch.copy_(inertia[:, None, :])
        coeff = torch.tensor(np.column_stack((rows[:, 8:10], np.zeros(n, dtype="f4"))))[
            :, None, :
        ].contiguous()
        view.set_material_properties(
            wp.from_torch(coeff, dtype=wp.float32), wp.from_torch(ids, dtype=wp.int32)
        )
        for attrs, row in zip(self._colors, rows):
            for j, attr in enumerate(attrs):
                value = self._palette[int(row[10 + int(j > 0)])]
                attr.Set([value])
                if attr.Get()[0] != value:
                    raise RuntimeError("USD color mismatch")
        self.readback()

    def readback(self):
        n = self.num_envs
        view = self.block.root_view
        mass = wp.to_torch(view.get_masses()).reshape(n).cpu().numpy().copy()
        inertia = wp.to_torch(view.get_inertias()).reshape(n, 9).cpu().numpy().copy()
        mat = (
            wp.to_torch(view.get_material_properties())
            .reshape(n, 3)
            .cpu()
            .numpy()
            .copy()
        )
        obs = np.column_stack([mass, mat[:, :2]])
        if not np.allclose(obs, self.trials[:, 7:10], atol=2e-6):
            print("readback", obs[:6], self.trials[:6, 7:10])
            raise RuntimeError("mass or material write failed")
        expected = (self.trials[:, 0] ** 2 * mass / 6)[:, None] * np.eye(3).reshape(
            1, 9
        )
        if not np.allclose(inertia, expected, rtol=0.0001, atol=1e-10) or np.any(
            mat[:, 2] != 0
        ):
            raise RuntimeError("inertia or restitution mismatch")
        self.observed = np.column_stack([self.initial_side, obs, inertia, mat[:, 2]])

    def _place_block(self, pose, env_ids):
        super()._place_block(pose, env_ids)
        pose[:, 2] = (
            self.scene.env_origins[env_ids, 2] + self.shape[env_ids, 0] / 2 + 0.001
        )

    def rollout_reset(
        self, data, *, protected=True, fault="none", legacy=False, observation=None
    ):
        self.configure(data)
        self.interlock = protected
        self.fault = fault
        self.legacy = legacy
        self.solver.wrist = self.original_wrist if legacy else self.upright
        self.abort = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.abort_tick = torch.full_like(self.abort, -1)
        self.started = torch.zeros_like(self.abort, dtype=torch.bool)
        self.command = torch.empty(LENGTH, self.num_envs, 8, device=self.device)
        self.cmd_velocity = torch.empty_like(self.command)
        self.sensed = (
            self.shape
            if observation is None
            else torch.tensor(observation[:, :4].copy(), device=self.device)
        )
        self.pick_z = (
            self.zero + 0.016
            if legacy
            else (
                self.sensed[:, 0]
                - 0.004
                + 0.25 * (self.sensed[:, 3] - 0.082).clamp(0, 0.016)
            ).clamp(0.022, 0.047)
        )
        obs = self.reset()[0]["policy"]
        self.readback()
        if (
            obs[:, :3] * obs.new_tensor([0.04, 0.045, np.deg2rad(40)]) - self.spawns
        ).abs().max() > 0.0001:
            raise RuntimeError("reset pose mismatch")
        if observation is not None:
            obs[:, :3] = torch.tensor(
                observation[:, 4:7].copy(), device=self.device
            ) / obs.new_tensor([0.04, 0.045, np.deg2rad(40)])
        # Equivalent faces of a square. Keep the actual quaternion unchanged.
        obs[:, 2] = (torch.remainder(40 * obs[:, 2] + 45, 90) - 45) / 40
        return obs

    def _pre_physics_step(self, actions):
        # Shared continuous command space. Size-dependent grasp height and common
        # task-space IK are part of the controller, not actions learned from labels.
        self.k = 0
        i = self.stage_no
        a = actions.clamp(-1, 1)
        if i in (4, 6, 7):
            return
        target = self.cmd.clone()
        steps = 1
        if i == 0:
            self.x = 0.300 + 0.055 * a[:, 0]
            self.y = -0.130 + 0.060 * a[:, 1]
            self.yaw = np.deg2rad(48.0) * a[:, 2]
            target[:, :6] = self._arm_target(
                self.x, self.y, self.zero + 0.065, self.yaw
            )
        elif i == 1:
            target[:, :6] = self._arm_target(self.x, self.y, self.pick_z, self.yaw)
        elif i == 2:
            gap = 0.043 - 0.025 * a[:, 0] if self.legacy else 0.034 - 0.024 * a[:, 0]
            if self.fault == "miss":
                gap = self.zero + 0.070
            target[:, 6] = gap / 2
            target[:, 7] = -target[:, 6]
        elif i == 3:
            self.height = 0.101 + 0.055 * a[:, 0]
            if self.fault == "short":
                self.height = self.zero + 0.061
            target[:, :6] = self._arm_target(self.x, self.y, self.height, self.zero)
            steps = 2
        elif i == 5:
            self.gx = 0.300 + 0.060 * a[:, 0]
            self.gy = 0.015 + 0.175 * a[:, 1]
            target[:, :6] = self._arm_target(self.gx, self.gy, self.height, self.zero)
            steps = 3
        elif i == 8:
            low = (
                0.047 - 0.019 * a[:, 0]
                if self.legacy
                else self.pick_z + 0.024 - 0.012 * a[:, 0]
            )
            target[:, :6] = self._arm_target(self.gx, self.gy, low, self.zero)
        elif i == 9:
            gap = 0.038 + 0.021 * a[:, 0] if self.legacy else 0.045 + 0.023 * a[:, 0]
            target[:, 6] = gap / 2
            target[:, 7] = -target[:, 6]
        elif i == 10:
            target[:, :6] = self._arm_target(
                self.gx, self.gy, self.zero + 0.145, self.zero
            )
        self.start = self.cmd.clone()
        self.delta = target - self.start
        self.start_i = i
        self.ticks = steps * TICKS - 7

    def _apply_action(self):
        frame = self.stage_no * TICKS + self.k
        self._capture(frame)
        if self.interlock and CLOSE <= frame <= LOW:
            reason = gate(frame, self.trace, self.loads, self.sensed)
            trigger = (self.abort == 0) & (reason != 0)
            self.abort_tick = torch.where(trigger, frame, self.abort_tick)
            self.abort = torch.where(trigger, reason, self.abort)
        if frame == UP:
            self.started = self.abort == 0
        self.k += 1
        t = min(1.0, ((self.stage_no - self.start_i) * TICKS + self.k) / self.ticks)
        step = t**3 * (10 + t * (-15 + 6 * t))
        goal = self.start + step * self.delta
        dq = self.delta * (30 * t * t * (1 - t) ** 2 * HZ / self.ticks)
        # Controlled fault injection in diagnostic simulation only. A jaw target
        # changes, never the cube pose, forces, state or a sensor value.
        fault_at = {
            "lift_slip": CLOSE + 29,
            "slip": UP + 46,
            "lower_slip": 8 * TICKS + 11,
        }.get(self.fault)
        if fault_at is not None and fault_at <= frame < LOW:
            goal[:, 6] = 0.035
            goal[:, 7] = -0.035
            dq[:, 6:] = 0
        held = (self.abort != 0)[:, None]
        self.cmd = torch.where(held, self.cmd, goal)
        dq = torch.where(held, 0.0, dq)
        self.command[frame] = self.cmd
        self.cmd_velocity[frame] = dq
        self.robot.set_joint_position_target_index(target=self.cmd)
        self.robot.set_joint_velocity_target_index(target=dq)

    def _get_rewards(self):
        self.stage_no += 1
        if self.stage_no == len(PHASES):
            self._capture(LENGTH)
            self.stats = judge(
                self.trace,
                self.velocity,
                self.loads,
                self.shape,
                self.abort,
                self.abort_tick,
                self.started,
            )
            return self.stats["success"].float()
        return self.zero
