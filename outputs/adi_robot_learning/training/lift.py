"""PiPER compact state-based lift. Import only inside the Kit process."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics
from isaaclab.sensors import ContactSensor, ContactSensorCfg
import isaaclab.sim as sim
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from simulation.sim_ik import IK
from simulation.scene import ASSET
from evaluation.judge import judge

TICKS = 48
X, Y = 0.30, -0.13
CUBE = 0.04
OBS = 11


def prepare(folder):
    """Resolve asset prim, derive the IK lattice. No demonstration or recorded action data."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    robot = stage.DefinePrim("/World/Piper", "Xform")
    robot.GetReferences().AddReference(str(ASSET), "/World/piper_camera")
    stage.SetDefaultPrim(robot)
    ik = IK(stage)
    rot = (
        Rotation.from_euler("y", -20, degrees=True).as_matrix()
        @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
        @ np.diag([1.0, -1.0, -1.0])
    )
    # Move the same joints with mirror-symmetric linear drives.
    for i in range(7, 9):
        prim = stage.GetPrimAtPath(f"/World/Piper/joints/joint{i}")
        UsdPhysics.DriveAPI.Get(prim, "linear").CreateTargetPositionAttr(
            0.035 if i == 7 else -0.035
        )
    table = []
    for y in np.linspace(-0.016, 0.016, 5):
        row = []
        q = np.deg2rad([0, 90, -50, 0, 50, 0])
        for z in np.linspace(0.016, 0.120, 9):
            q = ik.solve([X, Y + y, z], q, rot)
            row.append(q)
        table.append(row)
    asset = folder / "arm.usda"
    stage.GetRootLayer().Export(str(asset))
    return np.array(table), asset


@configclass
class LiftCfg(DirectRLEnvCfg):
    decimation = TICKS
    episode_length_s = 4 * TICKS / 120
    action_space = 1
    observation_space = OBS
    state_space = 0
    sim = sim.SimulationCfg(
        dt=1 / 120,
        render_interval=TICKS,
        physics_material=sim.RigidBodyMaterialCfg(
            static_friction=0.9, dynamic_friction=0.801, restitution=0.0
        ),
    )
    scene = InteractiveSceneCfg(
        num_envs=32, env_spacing=2.0, replicate_physics=True, clone_in_fabric=False
    )


class PiperLift(DirectRLEnv):
    """Three parameter decisions (lateral descent, aperture, rise), then a no-action hold."""

    cfg: LiftCfg

    def __init__(self, folder, n, seed):
        lattice, self.asset = prepare(folder)
        cfg = LiftCfg()
        cfg.seed = seed
        cfg.scene.num_envs = n
        self.initial = np.r_[lattice[2, 4], 0.035, -0.035]
        super().__init__(cfg)
        if list(self.robot.joint_names) != [f"joint{i}" for i in range(1, 9)]:
            raise RuntimeError(f"Joint order mismatch {self.robot.joint_names}")
        self.qgrid = torch.tensor(lattice, device=self.device, dtype=torch.float32)
        self.initial_q = torch.tensor(
            self.initial, device=self.device, dtype=torch.float32
        ).repeat(n, 1)
        self.cmd = self.initial_q.clone()
        self.dy = torch.zeros(n, device=self.device)
        self.stage_no = 0
        self.weights = (1.0, 2.0, 4.0)
        self.offsets = torch.zeros(n, device=self.device)
        self.record = False
        self.trace = []
        self.phase_rewards = []
        self.hold = []
        self.contact = []
        self.stats = None

    def _setup_scene(self):
        self.robot = Articulation(
            ArticulationCfg(
                prim_path="/World/envs/env_.*/Piper",
                spawn=sim.UsdFileCfg(
                    usd_path=str(self.asset),
                    activate_contact_sensors=True,
                    articulation_props=sim.ArticulationRootPropertiesCfg(
                        enabled_self_collisions=False,
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=4,
                    ),
                ),
                init_state=ArticulationCfg.InitialStateCfg(
                    joint_pos={
                        f"joint{i + 1}": float(q) for i, q in enumerate(self.initial)
                    }
                ),
                actuators={
                    "arm": ImplicitActuatorCfg(
                        joint_names_expr=["joint[1-6]"],
                        effort_limit_sim=100.0,
                        stiffness=3000.0,
                        damping=150.0,
                    ),
                    "fingers": ImplicitActuatorCfg(
                        joint_names_expr=["joint[78]"],
                        effort_limit_sim=15.0,
                        stiffness=800.0,
                        damping=30.0,
                    ),
                },
            )
        )
        self.block = RigidObject(
            RigidObjectCfg(
                prim_path="/World/envs/env_.*/Block",
                spawn=sim.CuboidCfg(
                    size=(CUBE,) * 3,
                    rigid_props=sim.RigidBodyPropertiesCfg(
                        solver_position_iteration_count=16,
                        solver_velocity_iteration_count=4,
                        max_depenetration_velocity=1.0,
                    ),
                    mass_props=sim.MassPropertiesCfg(mass=0.025),
                    collision_props=sim.CollisionPropertiesCfg(
                        contact_offset=0.001, rest_offset=0.0
                    ),
                    physics_material=sim.RigidBodyMaterialCfg(
                        static_friction=0.9, dynamic_friction=0.801, restitution=0.0
                    ),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(X, Y, 0.021)),
            )
        )
        desk = sim.CuboidCfg(
            size=(1.0, 0.8, 0.04),
            rigid_props=self._fixture_properties(),
            collision_props=sim.CollisionPropertiesCfg(
                contact_offset=0.001, rest_offset=0.0
            ),
        )
        desk.func("/World/envs/env_0/Table", desk, translation=(0.25, 0.0, -0.02))
        self.scene.articulations["piper"] = self.robot
        self.scene.rigid_objects["block"] = self.block
        self._extra_scene()
        self.fingers = []
        for index in (7, 8):
            sense = ContactSensor(
                ContactSensorCfg(
                    prim_path=f"/World/envs/env_.*/Piper/link{index}",
                    filter_prim_paths_expr=self._contact_filters(),
                )
            )
            self.fingers.append(sense)
            self.scene.sensors[f"finger{index}"] = sense
        self.scene.clone_environments(copy_from_source=False)

    def _fixture_properties(self):
        return None

    def _extra_scene(self):
        pass

    def _contact_filters(self):
        return ["/World/envs/env_.*/Block"]

    def _place_block(self, pose, env_ids):
        pose[:, 1] += self.offsets[env_ids]

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        # Synchronous full-horizon episodes only.
        if len(env_ids) != self.num_envs:
            raise RuntimeError("PiPER task requires a synchronized horizon")
        self.cmd.copy_(self.initial_q)
        self.dy.zero_()
        q = self.initial_q[env_ids]
        self.robot.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(q), env_ids=env_ids
        )
        self.robot.set_joint_position_target_index(target=q, env_ids=env_ids)
        self.robot.set_joint_velocity_target_index(
            target=torch.zeros_like(q), env_ids=env_ids
        )
        pose = self.block.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += self.scene.env_origins[env_ids]
        self._place_block(pose, env_ids)
        self.block.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.block.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros_like(q[:, :6]).contiguous(), env_ids=env_ids
        )
        self.stage_no = 0

    def _position(self):
        return self.block.data.root_pos_w.torch - self.scene.env_origins

    def _get_observations(self):
        q = self.robot.data.joint_pos.torch
        p = self._position()
        return {
            "policy": torch.cat(
                [
                    q[:, :6] / 2.0,
                    ((q[:, 6] - q[:, 7]) / 0.07).unsqueeze(1),
                    ((p[:, 1] - Y) / 0.012).unsqueeze(1),
                    ((p[:, 2] - 0.02) / 0.1).unsqueeze(1),
                    (self.dy / 0.016).unsqueeze(1),
                    torch.full_like(self.dy, self.stage_no / 3.0).unsqueeze(1),
                ],
                1,
            )
        }

    def _ik(self, z):
        # Bilinear interpolation in the prechecked fixed-orientation IK lattice.
        a = (self.dy / 0.008 + 2).clamp(0.0, 4.0)
        b = ((z - 0.016) / 0.013).clamp(0.0, 8.0)
        i, j = a.long().clamp(max=3), b.long().clamp(max=7)
        v = (b - j)[:, None]
        return torch.lerp(
            torch.lerp(self.qgrid[i, j], self.qgrid[i, j + 1], v),
            torch.lerp(self.qgrid[i + 1, j], self.qgrid[i + 1, j + 1], v),
            (a - i)[:, None],
        )

    def _pre_physics_step(self, actions):
        self.k = 0
        a = actions[:, 0].clamp(-1, 1)
        target = self.cmd.clone()
        if self.stage_no == 0:
            self.hold = []
            self.contact = []
            self.loads = []
            self.trace = []
            self.phase_rewards = []
            self.dy = 0.016 * a
            target[:, :6] = self._ik(torch.full_like(a, 0.016))
        if self.stage_no == 1:
            target[:, 6] = (0.044 - 0.026 * a) / 2
            target[:, 7] = -target[:, 6]
        if self.stage_no == 2:
            target[:, :6] = self._ik(0.069 + 0.05 * a)
        self.start = self.cmd.clone()
        self.delta = target - self.start

    def _loads(self):
        return torch.stack(
            [
                sensor.data.force_matrix_w.torch.reshape(self.num_envs, -1).norm(dim=1)
                for sensor in self.fingers
            ],
            dim=1,
        )

    def _sample(self):
        p = self._position()
        q = self.robot.data.joint_pos.torch
        if self.stage_no == 3:
            if self.k % 6 == 0:
                self.loads.append(self._loads())
            self.hold.append(torch.stack([p[:, 2], q[:, 6] - q[:, 7]], 1))
        if self.stage_no == 2:
            self.contact.append(p[:, 2].clone())
        if self.record:
            self.trace.append(
                torch.cat([q, p, self.block.data.root_quat_w.torch], 1).clone()
            )

    def _apply_action(self):
        self._sample()
        self.k += 1
        t = min(1.0, self.k / (TICKS - 5))
        s = t * t * t * (10 + t * (-15 + 6 * t))
        self.cmd = self.start + s * self.delta
        self.robot.set_joint_position_target_index(target=self.cmd)
        self.robot.set_joint_velocity_target_index(
            target=self.delta * (30 * t * t * (1 - t) ** 2 * 120 / (TICKS - 5))
        )

    def _get_dones(self):
        terminal = torch.full_like(
            self.episode_length_buf, self.stage_no == 3, dtype=torch.bool
        )
        return terminal, torch.zeros_like(terminal)

    def _get_rewards(self):
        p = self._position()
        q = self.robot.data.joint_pos.torch
        gap = q[:, 6] - q[:, 7]
        align = torch.exp(-((self.dy - self.offsets) / 0.009).square())
        load = (gap - (self.cmd[:, 6] - self.cmd[:, 7])).clamp(0, 0.012) / 0.012
        grasp = load * torch.exp(-((gap - CUBE) / 0.007).square())
        height = ((p[:, 2] - 0.02) / 0.09).clamp(0.0, 1.0)
        if self.stage_no == 0:
            raw = align
        elif self.stage_no == 1:
            self.grip_forces = self._loads()
            raw = grasp * (self.grip_forces.amin(1) > 0.02)
        elif self.stage_no == 2:
            raw = height
        else:
            self._sample()
            self.stats = judge(
                torch.stack(self.hold),
                torch.stack(self.contact),
                p,
                self.offsets,
                torch.stack(self.loads),
            )
            raw = height * self.stats["success"].float()
        self.phase_rewards.append(raw.clone())
        weight = self.weights[min(self.stage_no, 2)]
        self.stage_no += 1
        return weight * raw
