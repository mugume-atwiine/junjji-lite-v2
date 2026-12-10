"""A small simulator of Junji Lite v2 in plain torch. No Isaac, no GPU needed.

Why it exists: Isaac Sim needs an RTX GPU and minutes to start. This runs anywhere in seconds, with the same
tasks, sensors, rewards and observation layout, so you can check a model or a training script before
spending GPU time. It is NOT a replacement: the physics is the textbook two-wheel inverted pendulum (no wheel
slip, flat floor, nothing can be bumped into) and the camera is a simple ray caster with flat colours.
A policy trained here needs fine-tuning in Isaac Lab; do not put one straight on the robot.

    LiteBalanceEnv   same observations and actions as Junji-Lite2-Balance-v0
    LiteVisionEnv    same observations and actions as Junji-Lite2-Vision-*-v0
"""
from __future__ import annotations

import math

import torch

from .logic import (CONTROL_DT, CRITIC_DIM, FALL_PITCH, BalanceCfg, BalanceLogic, RobotState, VisionCfg, VisionLogic)
from .params import G, RobotParams, load_params
from .tasks import COLORS, TaskWorld

PHYSICS_DT = 0.005


class PendulumPhysics:
    """Two-wheel inverted pendulum on a flat floor, one per environment."""

    def __init__(self, p: RobotParams, num_envs: int, device, randomize: bool = True):
        self.p, self.n, self.device, self.randomize = p, num_envs, device, randomize
        z = lambda *s: torch.zeros(*s, device=device)
        self.pos, self.yaw, self.yaw_rate = z(num_envs, 2), z(num_envs), z(num_envs)
        self.v, self.pitch, self.pitch_rate = z(num_envs), z(num_envs), z(num_envs)
        self.wheel_pos = z(num_envs, 2)
        self.mass = torch.full((num_envs,), p.body_mass, device=device)
        self.l = torch.full((num_envs,), p.com_height, device=device)
        self.inertia_yaw = 1.3e-3

    def reset(self, env_ids, pose: torch.Tensor, level: float = 1.0):
        n = len(env_ids)
        self.pos[env_ids], self.yaw[env_ids] = pose[:, :2], pose[:, 2]
        self.v[env_ids] = 0.0
        self.yaw_rate[env_ids] = 0.0
        self.pitch[env_ids] = (torch.rand(n, device=self.device) * 2 - 1) * (0.03 + 0.12 * level)
        self.pitch_rate[env_ids] = 0.0
        self.wheel_pos[env_ids] = 0.0
        if self.randomize:
            u = lambda lo, hi: 1.0 + level * (torch.empty(n, device=self.device).uniform_(lo, hi) - 1.0)
            self.mass[env_ids] = self.p.body_mass * u(0.85, 1.2)
            self.l[env_ids] = self.p.com_height + level * torch.empty(n, device=self.device).uniform_(-0.012, 0.015)

    def wheel_vel(self) -> torch.Tensor:
        half = self.yaw_rate * self.p.track / 2
        return torch.stack([self.v - half, self.v + half], dim=1) / self.p.wheel_radius - self.pitch_rate.unsqueeze(1)

    def step(self, torque: torch.Tensor, push: torch.Tensor | None = None):
        p, dt = self.p, PHYSICS_DT
        r, mw, iw = p.wheel_radius, p.wheel_mass, p.wheel_spin_inertia
        tau = torque.sum(dim=1)
        th, thd = self.pitch, self.pitch_rate
        m11 = self.mass + 2 * mw + 2 * iw / r ** 2
        m12 = self.mass * self.l * torch.cos(th)
        m22 = p.body_pitch_inertia + self.mass * self.l ** 2
        f = push if push is not None else 0.0
        rhs1 = tau / r + self.mass * self.l * torch.sin(th) * thd ** 2 + f
        rhs2 = -tau + self.mass * G * self.l * torch.sin(th) + f * self.l * torch.cos(th)
        det = m11 * m22 - m12 ** 2
        acc = (m22 * rhs1 - m12 * rhs2) / det
        thdd = (m11 * rhs2 - m12 * rhs1) / det
        yawdd = ((torque[:, 1] - torque[:, 0]) / r * p.track / 2 - 2e-3 * self.yaw_rate) / self.inertia_yaw
        self.v = self.v + acc * dt
        self.pitch_rate = thd + thdd * dt
        self.yaw_rate = self.yaw_rate + yawdd * dt
        self.pitch = th + self.pitch_rate * dt
        self.yaw = self.yaw + self.yaw_rate * dt
        self.pos = self.pos + self.v.unsqueeze(1) * torch.stack([torch.cos(self.yaw), torch.sin(self.yaw)], dim=1) * dt
        self.wheel_pos = self.wheel_pos + self.wheel_vel() * dt

    def state(self) -> RobotState:
        yaw = torch.atan2(torch.sin(self.yaw), torch.cos(self.yaw))
        return RobotState(self.pitch, self.pitch_rate, yaw, self.yaw_rate, self.wheel_pos, self.wheel_vel(), self.pos, self.v)


class LiteRenderer:
    """What the ESP32-CAM would see, by casting one ray per pixel at the floor, the walls and upright cylinders."""

    def __init__(self, p: RobotParams, world: TaskWorld, height: int, width: int, device):
        self.p, self.world, self.h, self.w, self.device = p, world, height, width, device
        u = (torch.arange(width, device=device) + 0.5) / width * 2 - 1
        v = (torch.arange(height, device=device) + 0.5) / height * 2 - 1
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        self.ray = torch.stack([torch.ones_like(uu), -math.tan(p.cam_hfov / 2) * uu, -math.tan(p.cam_vfov / 2) * vv], dim=-1)   # fwd, left, up
        cfg = world.cfg
        self.obj_h = torch.tensor(list(cfg.obstacle_height) + [2 * cfg.target_radius, cfg.person_height], device=device)
        self.obj_r = torch.cat([world.obst_r, torch.tensor([cfg.target_radius, cfg.person_radius], device=device)])
        self.obj_rgb = torch.tensor(list(COLORS["obstacles"])[:cfg.num_obstacles] + [COLORS["target"], COLORS["person"]], device=device)
        self.floor_gain = torch.ones(world.n, device=device)

    def reset(self, env_ids, level: float = 1.0):
        self.floor_gain[env_ids] = 1 + level * (torch.rand(len(env_ids), device=self.device) * 0.5 - 0.25)

    def render(self, s: RobotState) -> torch.Tensor:
        p, W, cfg, n = self.p, self.world, self.world.cfg, self.world.n
        tilt = (p.cam_pitch_down + s.pitch).view(n, 1, 1)
        c, sn = torch.cos(tilt), torch.sin(tilt)
        fx, fl, fz = self.ray[..., 0], self.ray[..., 1], self.ray[..., 2]
        dx = fx * c + fz * sn                      # forward, after tilting the camera down
        dz = -fx * sn + fz * c
        cy, sy = torch.cos(s.yaw).view(n, 1, 1), torch.sin(s.yaw).view(n, 1, 1)
        wx, wy = dx * cy - fl * sy, dx * sy + fl * cy
        horiz = torch.sqrt(wx ** 2 + wy ** 2).clamp(min=1e-6)
        ux, uy, slope = wx / horiz, wy / horiz, dz / horiz              # unit direction on the floor; rise per metre
        cam_h = p.cam_height * torch.cos(s.pitch).view(n, 1, 1)
        ox = (s.pos[:, 0] + p.cam_pos[0] * torch.cos(s.yaw)).view(n, 1, 1)
        oy = (s.pos[:, 1] + p.cam_pos[0] * torch.sin(s.yaw)).view(n, 1, 1)
        far = 50.0
        # floor
        t_floor = torch.where(slope < -1e-4, cam_h / (-slope).clamp(min=1e-4), torch.full_like(slope, far))
        gx, gy = ox + t_floor * ux, oy + t_floor * uy
        checker = ((torch.floor(gx / 0.25) + torch.floor(gy / 0.25)) % 2) * 0.05
        floor = torch.tensor(COLORS["floor"], device=self.device) * (self.floor_gain.view(n, 1, 1, 1) * (1 - checker.unsqueeze(-1)))
        rel_x, rel_y = gx - W.loop_c[:, 0].view(n, 1, 1), gy - W.loop_c[:, 1].view(n, 1, 1)
        phi = torch.atan2(rel_y, rel_x)
        a, ph, r0 = W.loop_a, W.loop_p, W.loop_r0.view(n, 1, 1)
        r_loop = r0 * (1 + a[:, 0].view(n, 1, 1) * torch.cos(2 * phi + ph[:, 0].view(n, 1, 1)) + a[:, 1].view(n, 1, 1) * torch.cos(3 * phi + ph[:, 1].view(n, 1, 1)))
        on_line = ((torch.sqrt(rel_x ** 2 + rel_y ** 2) - r_loop).abs() < cfg.line_width / 2) & W.is_task("line").view(n, 1, 1)
        img = torch.where(on_line.unsqueeze(-1), torch.tensor(COLORS["line"], device=self.device), floor)
        depth = t_floor
        # walls
        A = cfg.arena
        tx = torch.where(ux.abs() > 1e-6, (torch.sign(ux) * A - ox) / ux, torch.full_like(ux, far))
        ty = torch.where(uy.abs() > 1e-6, (torch.sign(uy) * A - oy) / uy, torch.full_like(uy, far))
        t_wall = torch.minimum(tx, ty).clamp(min=0.0)
        z_wall = cam_h + t_wall * slope
        shade = torch.where(tx < ty, 1.0, 0.88).unsqueeze(-1)
        wall_rgb = torch.where((z_wall <= cfg.wall_height).unsqueeze(-1), torch.tensor(COLORS["wall"], device=self.device) * shade,
                               torch.tensor(COLORS["room"], device=self.device))
        behind_wall = t_wall < depth
        img = torch.where(behind_wall.unsqueeze(-1), wall_rgb, img)
        depth = torch.minimum(depth, t_wall)
        # upright cylinders: obstacles, the target, the person
        centres = torch.cat([W.obst_xy, W.goal_xy.unsqueeze(1), W.person_xy().unsqueeze(1)], dim=1)
        active = torch.cat([W.obst_active, W.is_task("goto").unsqueeze(1), W.is_task("follow").unsqueeze(1)], dim=1)
        for k in range(centres.shape[1]):
            mx, my = centres[:, k, 0].view(n, 1, 1) - ox, centres[:, k, 1].view(n, 1, 1) - oy
            tp = mx * ux + my * uy
            d2 = mx ** 2 + my ** 2 - tp ** 2
            rr = self.obj_r[k] ** 2
            t = tp - torch.sqrt((rr - d2).clamp(min=0.0))
            z = cam_h + t * slope
            hit = (d2 <= rr) & (t > 0.01) & (t < depth) & (z >= 0) & (z <= self.obj_h[k]) & active[:, k].view(n, 1, 1)
            lit = (0.65 + 0.35 * (1 - d2 / rr).clamp(0, 1)).unsqueeze(-1)
            img = torch.where(hit.unsqueeze(-1), self.obj_rgb[k] * lit, img)
            depth = torch.where(hit, t, depth)
        return img.clamp(0, 1)


# ====================================================================== environments
class _LiteEnv:
    def __init__(self, num_envs: int, device, episode_s: float, step_dt: float):
        self.num_envs, self.device = num_envs, torch.device(device)
        self.max_episode_length = int(round(episode_s / step_dt))
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.extras: dict = {}

    @property
    def level(self) -> float:
        return self.logic.level

    @level.setter
    def level(self, v: float):
        self.logic.level = float(v)

    def close(self):
        pass


class LiteBalanceEnv(_LiteEnv):
    def __init__(self, num_envs: int = 256, device="cpu", cfg: BalanceCfg | None = None, params: RobotParams | None = None):
        self.cfg, self.p = cfg or BalanceCfg(), params or load_params()
        super().__init__(num_envs, device, self.cfg.episode_s, CONTROL_DT)
        self.logic = BalanceLogic(self.p, self.cfg, num_envs, self.device)
        self.phys = PendulumPhysics(self.p, num_envs, self.device, self.cfg.randomize)
        self.obs_dim, self.act_dim, self.critic_dim = self.cfg.obs_dim, self.cfg.act_dim, CRITIC_DIM

    def _obs(self):
        s = self.phys.state()
        return {"policy": self.logic.observe(s), "critic": self.logic.privileged(s)}

    def _reset_idx(self, ids):
        pose = torch.zeros(len(ids), 3, device=self.device)
        self.phys.reset(ids, pose, self.logic.level)
        self.logic.reset(ids, self.phys.wheel_pos[ids])
        self.episode_length_buf[ids] = 0

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._obs(), {}

    def step(self, action: torch.Tensor):
        self.logic.pre_step(action)
        for _ in range(int(round(CONTROL_DT / PHYSICS_DT))):
            self.phys.step(self.logic.torque(self.phys.wheel_vel()), self.logic.push)
        self.episode_length_buf += 1
        s = self.phys.state()
        rew, terminated, info = self.logic.reward_done(s)
        truncated = self.episode_length_buf >= self.max_episode_length
        self.extras = {"metrics": info}
        ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self._reset_idx(ids)
        return self._obs(), rew, terminated, truncated, self.extras


class LiteVisionEnv(_LiteEnv):
    def __init__(self, num_envs: int = 64, device="cpu", cfg: VisionCfg | None = None, params: RobotParams | None = None):
        self.cfg, self.p = cfg or VisionCfg(), params or load_params()
        super().__init__(num_envs, device, self.cfg.episode_s, self.cfg.task.dt)
        self.logic = VisionLogic(self.p, self.cfg, num_envs, self.device)
        self.phys = PendulumPhysics(self.p, num_envs, self.device, self.cfg.randomize)
        h, w = self.cfg.image_hw
        self.renderer = LiteRenderer(self.p, self.logic.world, h, w, self.device)
        self.image_shape = (h, w, 1 if self.cfg.grayscale else 3)
        self.state_dim, self.act_dim = self.cfg.state_dim, self.cfg.act_dim

    @property
    def world(self) -> TaskWorld:
        return self.logic.world

    def _reset_idx(self, ids):
        pose = self.logic.reset(ids, torch.zeros(len(ids), 2, device=self.device))
        self.phys.reset(ids, pose, 0.3 * self.logic.level)
        self.renderer.reset(ids, self.logic.level)
        self.episode_length_buf[ids] = 0

    def _obs(self):
        s = self.phys.state()
        return {"policy": self.logic.observe(s, self.renderer.render(s))}

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        return self._obs(), {}

    def step(self, action: torch.Tensor):
        self.logic.pre_step(action)
        sub = int(round(CONTROL_DT / PHYSICS_DT))
        for _ in range(self.cfg.control_per_policy_step):
            self.logic.control(self.phys.state())
            for _ in range(sub):
                self.phys.step(self.logic.torque(self.phys.wheel_vel()))
        self.episode_length_buf += 1
        rew, terminated, info = self.logic.post_step(self.phys.state())
        truncated = self.episode_length_buf >= self.max_episode_length
        self.extras = {"metrics": self.world.metrics(), "events": info}
        ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self.extras["final_metrics"] = {k: v[ids].clone() for k, v in self.world.metrics().items()}
            self.extras["final_task"] = self.world.task_id[ids].clone()
            self._reset_idx(ids)
        return self._obs(), rew, terminated, truncated, self.extras


assert FALL_PITCH > 0
