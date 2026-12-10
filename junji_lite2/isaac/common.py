"""Small helpers shared by the two Isaac Lab environments."""
from __future__ import annotations

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..core.logic import RobotState, quat_from_yaw_pitch, yaw_pitch_from_quat


@configclass
class RobotRandomization:
    """Physical differences between one printed robot and the next. Drawn once, when the simulation starts."""

    body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link"), "mass_distribution_params": (0.85, 1.2), "operation": "scale"},
    )
    tyre_grip = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel"), "static_friction_range": (0.5, 1.1),
                "dynamic_friction_range": (0.5, 1.1), "restitution_range": (0.0, 0.0), "num_buckets": 32},
    )


def robot_state(robot: Articulation, wheel_ids, env_origins: torch.Tensor) -> RobotState:
    d = robot.data
    pitch, yaw = yaw_pitch_from_quat(d.root_quat_w)
    v = d.root_lin_vel_w
    v_fwd = v[:, 0] * torch.cos(yaw) + v[:, 1] * torch.sin(yaw)
    return RobotState(
        pitch=pitch, pitch_rate=d.root_ang_vel_b[:, 1], yaw=yaw, yaw_rate=d.root_ang_vel_w[:, 2],
        wheel_pos=d.joint_pos[:, wheel_ids], wheel_vel=d.joint_vel[:, wheel_ids],
        pos=d.root_pos_w[:, :2] - env_origins[:, :2], v_fwd=v_fwd,
    )


def place_robot(robot: Articulation, env_ids: torch.Tensor, env_origins: torch.Tensor, pose_xy_yaw: torch.Tensor, pitch: torch.Tensor):
    """Put the robots of env_ids at (x, y, yaw) in their own arenas, leaning by `pitch`, wheels still."""
    root = robot.data.default_root_state[env_ids].clone()
    root[:, :2] = pose_xy_yaw[:, :2]
    root[:, :3] += env_origins[env_ids]
    root[:, 3:7] = quat_from_yaw_pitch(pose_xy_yaw[:, 2], pitch)
    root[:, 7:] = 0.0
    robot.write_root_pose_to_sim(root[:, :7], env_ids)
    robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
    jp = robot.data.default_joint_pos[env_ids].clone()
    jv = torch.zeros_like(jp)
    robot.write_joint_state_to_sim(jp, jv, None, env_ids)
    return jp
