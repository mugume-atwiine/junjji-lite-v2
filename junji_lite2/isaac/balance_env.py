"""Junji-Lite2-Balance-v0: stay upright and follow speed and turn commands. State only, 100 Hz.

This is the layer that will run on the ESP32 DevKit. Observations, rewards and the motor and sensor models
are in junji_lite2/core/logic.py (BalanceLogic), shared with the lite simulator.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass

from ..core.logic import CONTROL_DT, BalanceCfg, BalanceLogic
from .common import RobotRandomization, place_robot, robot_state
from .robot_cfg import FLOOR_MATERIAL, JUNJI_LITE_V2_CFG, PARAMS, WHEEL_JOINTS


@configclass
class JunjiLite2BalanceEnvCfg(DirectRLEnvCfg):
    logic: BalanceCfg = BalanceCfg()
    # 200 Hz physics, 100 Hz control
    decimation = 2
    sim: SimulationCfg = SimulationCfg(dt=CONTROL_DT / 2, render_interval=2)
    episode_length_s = 10.0
    action_space = 2
    observation_space = 9
    state_space = 0
    robot_cfg: ArticulationCfg = JUNJI_LITE_V2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=1.5, replicate_physics=True)
    events: RobotRandomization = RobotRandomization()


class JunjiLite2BalanceEnv(DirectRLEnv):
    cfg: JunjiLite2BalanceEnvCfg

    def __init__(self, cfg: JunjiLite2BalanceEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.wheel_ids, _ = self.robot.find_joints(WHEEL_JOINTS, preserve_order=True)
        self.base_id, _ = self.robot.find_bodies("base_link")
        self.logic = BalanceLogic(PARAMS, cfg.logic, self.num_envs, self.device)
        self.obs_dim, self.act_dim = cfg.logic.obs_dim, cfg.logic.act_dim
        self._force = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._torque = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._com = torch.tensor([PARAMS.com_forward, 0.0, PARAMS.com_height], device=self.device).repeat(self.num_envs, 1, 1)

    # the trainer raises this from 0 (easy) to 1 (full randomisation, shoves and commands)
    @property
    def level(self) -> float:
        return self.logic.level

    @level.setter
    def level(self, value: float):
        self.logic.level = float(value)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(physics_material=FLOOR_MATERIAL))
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.robot
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    def _state(self):
        return robot_state(self.robot, self.wheel_ids, self.scene.env_origins)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.logic.pre_step(actions)
        self._force[:, 0, 0] = self.logic.push                     # the random shove, at the centre of mass
        self.robot.set_external_force_and_torque(self._force, self._torque, positions=self._com, body_ids=self.base_id)

    def _apply_action(self):
        torque = self.logic.torque(self.robot.data.joint_vel[:, self.wheel_ids])
        self.robot.set_joint_effort_target(torque, joint_ids=self.wheel_ids)

    def _get_observations(self) -> dict:
        return {"policy": self.logic.observe(self._state())}

    def _get_rewards(self) -> torch.Tensor:
        return self._reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._reward, fallen, info = self.logic.reward_done(self._state())
        self.extras["metrics"] = info
        return fallen, self.episode_length_buf >= self.max_episode_length - 1

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        n = len(env_ids)
        pose = torch.zeros(n, 3, device=self.device)
        pose[:, 2] = (torch.rand(n, device=self.device) * 2 - 1) * 3.14159
        lean = (torch.rand(n, device=self.device) * 2 - 1) * (0.03 + 0.12 * self.logic.level)
        jp = place_robot(self.robot, env_ids, self.scene.env_origins, pose, lean)
        self.logic.reset(env_ids, jp[:, self.wheel_ids])
