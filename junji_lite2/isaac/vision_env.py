"""Junji-Lite2-Vision-*-v0: the four camera tasks (avoid, goto, line, follow, or all mixed).

Two layers, like the real robot:
    camera policy, 10 Hz   image + state  ->  speed and turn command        (laptop / ESP32-CAM)
    balance layer, 100 Hz  IMU + wheel sensors -> motor duty                (ESP32 DevKit; PID or a trained policy)
The camera is a TiledCamera placed where the CAD puts the ESP32-CAM lens (junji_lite_v2_frames.json), with the
stock OV2640 field of view. Its frames go through core/camera_fx.py (delay, noise, exposure, JPEG look).

Each environment is a 3 x 3 m walled arena holding every object any task needs; objects a task does not use are
parked under the floor. Layout, rewards, sonar and the expert are in junji_lite2/core (shared with the lite simulator).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObjectCfg, RigidObjectCollection, RigidObjectCollectionCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from ..core.logic import CONTROL_DT, VisionCfg, VisionLogic
from ..core.tasks import COLORS, TaskCfg
from .common import RobotRandomization, place_robot, robot_state
from .robot_cfg import FLOOR_MATERIAL, JUNJI_LITE_V2_CFG, PARAMS, WHEEL_JOINTS

PHYSICS_DT = CONTROL_DT / 2          # 200 Hz
PARK_Z = -5.0                        # where unused objects wait
_T = TaskCfg()
RENDER_HW = (120, 160)               # QQVGA, an ESP32-CAM frame size; averaged down to VisionCfg.image_hw for the policy


def _camera_cfg() -> TiledCameraCfg:
    p = PARAMS
    half = p.cam_pitch_down / 2
    return TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/base_link/esp32cam",
        # "world" convention: the camera looks along +x with +z up, then is pitched down about +y
        offset=TiledCameraCfg.OffsetCfg(pos=p.cam_pos, rot=(math.cos(half), 0.0, math.sin(half), 0.0), convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            # only the ratio matters: horizontal field of view = 2 * atan(aperture / (2 * focal length)) = 54 deg (stock lens)
            focal_length=24.0, horizontal_aperture=48.0 * math.tan(p.cam_hfov / 2), focus_distance=400.0, clipping_range=(0.02, 20.0)
        ),
        width=RENDER_HW[1], height=RENDER_HW[0],
    )


def _kinematic(collide: bool = True) -> dict:
    return dict(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=collide),
    )


def _mat(rgb) -> sim_utils.PreviewSurfaceCfg:
    return sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb), roughness=0.8, metallic=0.0)


def _objects_cfg(t: TaskCfg) -> RigidObjectCollectionCfg:
    """Order matters: obstacles, target, person, line tiles. vision_env indexes the collection in this order."""
    objs = {}
    parked = RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, PARK_Z))
    for i, (r, h) in enumerate(zip(t.obstacle_radius, t.obstacle_height)):
        shape = (sim_utils.CylinderCfg(radius=r, height=h, visual_material=_mat(COLORS["obstacles"][i]), **_kinematic()) if i % 2 == 0 else
                 sim_utils.CuboidCfg(size=(1.6 * r, 1.6 * r, h), visual_material=_mat(COLORS["obstacles"][i]), **_kinematic()))
        objs[f"obstacle_{i}"] = RigidObjectCfg(prim_path=f"/World/envs/env_.*/Obstacle_{i}", spawn=shape, init_state=parked)
    objs["target"] = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Target", init_state=parked,
        spawn=sim_utils.SphereCfg(radius=t.target_radius, visual_material=_mat(COLORS["target"]), **_kinematic()))
    objs["person"] = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Person", init_state=parked,
        spawn=sim_utils.CylinderCfg(radius=t.person_radius, height=t.person_height, visual_material=_mat(COLORS["person"]), **_kinematic()))
    tile_len = 2 * math.pi * t.line_radius * 1.25 / t.line_tiles
    for i in range(t.line_tiles):
        objs[f"tile_{i:02d}"] = RigidObjectCfg(
            prim_path=f"/World/envs/env_.*/Tile_{i:02d}", init_state=parked,
            spawn=sim_utils.CuboidCfg(size=(tile_len, t.line_width, 0.002), visual_material=_mat(COLORS["line"]), **_kinematic(collide=False)))
    return RigidObjectCollectionCfg(rigid_objects=objs)


@configclass
class JunjiLite2VisionEnvCfg(DirectRLEnvCfg):
    logic: VisionCfg = VisionCfg()
    # 200 Hz physics; the camera policy acts every 20 physics steps = 10 Hz; one render per policy step
    decimation = 20
    sim: SimulationCfg = SimulationCfg(dt=PHYSICS_DT, render_interval=20)
    episode_length_s = 30.0
    action_space = 2
    observation_space = {"image": [60, 80, 3], "state": 13}
    state_space = 0
    num_rerenders_on_reset = 1           # so the first frame after a reset shows the new arena, not the old one
    robot_cfg: ArticulationCfg = JUNJI_LITE_V2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    camera: TiledCameraCfg = _camera_cfg()
    objects: RigidObjectCollectionCfg = _objects_cfg(_T)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=2 * _T.arena + 1.0, replicate_physics=True)
    viewer: ViewerCfg = ViewerCfg(eye=(3.5, 3.5, 3.0))
    events: RobotRandomization = RobotRandomization()

    def __post_init__(self):
        h, w = self.logic.image_hw
        self.observation_space = {"image": [h, w, 1 if self.logic.grayscale else 3], "state": self.logic.state_dim}
        self.episode_length_s = self.logic.episode_s


def _task_cfg(name: str):
    @configclass
    class Cfg(JunjiLite2VisionEnvCfg):
        logic: VisionCfg = VisionCfg(task=TaskCfg(task=name))
    Cfg.__name__ = f"JunjiLite2Vision{name.capitalize()}EnvCfg"
    return Cfg


JunjiLite2VisionAvoidEnvCfg = _task_cfg("avoid")
JunjiLite2VisionGotoEnvCfg = _task_cfg("goto")
JunjiLite2VisionLineEnvCfg = _task_cfg("line")
JunjiLite2VisionFollowEnvCfg = _task_cfg("follow")
JunjiLite2VisionMixedEnvCfg = _task_cfg("mixed")


class JunjiLite2VisionEnv(DirectRLEnv):
    cfg: JunjiLite2VisionEnvCfg

    def __init__(self, cfg: JunjiLite2VisionEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.observation_space = {"image": [cfg.logic.image_hw[0], cfg.logic.image_hw[1], 1 if cfg.logic.grayscale else 3],
                                 "state": cfg.logic.state_dim}
        super().__init__(cfg, render_mode, **kwargs)
        self.wheel_ids, _ = self.robot.find_joints(WHEEL_JOINTS, preserve_order=True)
        self.logic = VisionLogic(PARAMS, cfg.logic, self.num_envs, self.device)
        t = cfg.logic.task
        K, T = t.num_obstacles, t.line_tiles
        self.i_obst, self.i_target, self.i_person = slice(0, K), K, K + 1
        self.i_tiles = slice(K + 2, K + 2 + T)
        self.person_ids = torch.tensor([K + 1], device=self.device)
        self.num_objects = K + 2 + T
        heights = list(t.obstacle_height) + [2 * t.target_radius, t.person_height] + [0.002] * T
        self.obj_z = torch.tensor(heights, device=self.device) / 2 + 0.0005
        self.obj_z[self.i_tiles] = 0.0015
        h, w = cfg.logic.image_hw
        self.image_shape = (h, w, 1 if cfg.logic.grayscale else 3)
        self.state_dim, self.act_dim = cfg.logic.state_dim, cfg.logic.act_dim
        self._substep = 0
        self._all = torch.arange(self.num_envs, device=self.device)

    @property
    def level(self) -> float:
        return self.logic.level

    @level.setter
    def level(self, value: float):
        self.logic.level = float(value)

    @property
    def world(self):
        return self.logic.world

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        t = self.cfg.logic.task
        A, hw = t.arena, t.wall_height
        self.robot = Articulation(self.cfg.robot_cfg)
        self.camera = TiledCamera(self.cfg.camera)
        self.objects = RigidObjectCollection(self.cfg.objects)
        static = dict(collision_props=sim_utils.CollisionPropertiesCfg())
        floor = sim_utils.CuboidCfg(size=(2 * A + 0.2, 2 * A + 0.2, 0.05), visual_material=_mat(COLORS["floor"]),
                                    physics_material=FLOOR_MATERIAL, **static)
        floor.func("/World/envs/env_.*/Floor", floor, translation=(0.0, 0.0, -0.025))
        walls = (((0.0, A + 0.025, hw / 2), (2 * A + 0.1, 0.05, hw)), ((0.0, -A - 0.025, hw / 2), (2 * A + 0.1, 0.05, hw)),
                 ((A + 0.025, 0.0, hw / 2), (0.05, 2 * A + 0.1, hw)), ((-A - 0.025, 0.0, hw / 2), (0.05, 2 * A + 0.1, hw)))
        for i, (pos, size) in enumerate(walls):
            wall = sim_utils.CuboidCfg(size=size, visual_material=_mat(COLORS["wall"]), **static)
            wall.func(f"/World/envs/env_.*/Wall_{i}", wall, translation=pos)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["esp32cam"] = self.camera
        self.scene.rigid_object_collections["objects"] = self.objects
        dome = sim_utils.DomeLightCfg(intensity=1500.0, color=COLORS["room"])
        dome.func("/World/DomeLight", dome)
        sun = sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 0.98, 0.95), angle=3.0)
        sun.func("/World/Sun", sun, orientation=(0.92, 0.2, 0.33, 0.0))

    def _state(self):
        return robot_state(self.robot, self.wheel_ids, self.scene.env_origins)

    def _write_objects(self, env_ids: torch.Tensor, only_person: bool = False):
        """Move the kinematic objects to where the task layout says. Unused ones are parked under the floor."""
        L = self.world.layout()
        n = len(env_ids)
        org = self.scene.env_origins[env_ids]
        pose = torch.zeros(n, self.num_objects, 7, device=self.device)
        pose[..., 3] = 1.0
        pose[..., 2] = PARK_Z

        def put(sl, xy, active, yaw=None):
            p = pose[:, sl]
            p[..., :2] = xy + org[:, None, :2] if xy.dim() == 3 else xy + org[:, :2]
            z = self.obj_z[sl] + org[:, 2:3] if xy.dim() == 3 else self.obj_z[sl] + org[:, 2]
            p[..., 2] = torch.where(active, z, torch.full_like(z, PARK_Z))
            if yaw is not None:
                p[..., 3], p[..., 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
            pose[:, sl] = p

        put(self.i_person, L["person_xy"][env_ids], L["person_active"][env_ids])
        if only_person:
            self.objects.write_object_pose_to_sim(pose[:, self.i_person:self.i_person + 1], env_ids, self.person_ids)
            return
        put(self.i_obst, L["obst_xy"][env_ids], L["obst_active"][env_ids])
        put(self.i_target, L["target_xy"][env_ids], L["target_active"][env_ids])
        put(self.i_tiles, L["tile_xy"][env_ids], L["tile_active"][env_ids].unsqueeze(1).expand(-1, self.cfg.logic.task.line_tiles),
            L["tile_yaw"][env_ids])
        self.objects.write_object_pose_to_sim(pose, env_ids)

    # ------------------------------------------------------------------ step
    def _pre_physics_step(self, actions: torch.Tensor):
        self.logic.pre_step(actions)
        self._substep = 0

    def _apply_action(self):
        if self._substep % 2 == 0:                                  # the 100 Hz balance layer
            self.logic.control(self._state())
        self._substep += 1
        torque = self.logic.torque(self.robot.data.joint_vel[:, self.wheel_ids])
        self.robot.set_joint_effort_target(torque, joint_ids=self.wheel_ids)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._reward, terminated, events = self.logic.post_step(self._state())
        self._write_objects(self._all, only_person=True)             # the person walks on
        moved = events["arrived"].nonzero(as_tuple=False).squeeze(-1)
        if len(moved) > 0:
            self._write_objects(moved)                               # a reached target jumps to its next place
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        self.extras["events"] = events
        self.extras["metrics"] = self.world.metrics()
        ended = (terminated | time_out).nonzero(as_tuple=False).squeeze(-1)
        if len(ended) > 0:
            self.extras["final_metrics"] = {k: v[ended].clone() for k, v in self.world.metrics().items()}
            self.extras["final_task"] = self.world.task_id[ended].clone()
        else:
            self.extras.pop("final_metrics", None)
            self.extras.pop("final_task", None)
        return terminated, time_out

    def _get_rewards(self) -> torch.Tensor:
        return self._reward

    def _get_observations(self) -> dict:
        rgb = self.camera.data.output["rgb"][..., :3].float() / 255.0            # (N, 120, 160, 3)
        h, w = self.cfg.logic.image_hw
        if rgb.shape[1:3] != (h, w):
            rgb = F.adaptive_avg_pool2d(rgb.permute(0, 3, 1, 2), (h, w)).permute(0, 2, 3, 1)
        return {"policy": self.logic.observe(self._state(), rgb)}

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        n = len(env_ids)
        jp = self.robot.data.default_joint_pos[env_ids]
        pose = self.logic.reset(env_ids, jp[:, self.wheel_ids])
        lean = (torch.rand(n, device=self.device) * 2 - 1) * 0.04 * self.logic.level
        place_robot(self.robot, env_ids, self.scene.env_origins, pose, lean)
        self._write_objects(env_ids)
