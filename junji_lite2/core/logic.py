"""Everything about the two kinds of environment that does not depend on the simulator.

A simulator back end (Isaac Lab, or the torch 'lite' simulator) only has to:
  * hand over the robot's state as a RobotState,
  * apply the wheel torques this file returns,
  * for the camera tasks: put the objects where TaskWorld.layout() says and hand over the camera frame.
Observations, rewards, end-of-episode rules, sensor models and the low-level controller are all here,
so they are identical in both back ends and can be tested without a GPU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .balance import BalanceController, BalanceGains
from .camera_fx import Esp32CamFX
from .encoder import SlotEncoder
from .motor import TTMotor
from .params import RobotParams
from .tasks import TASKS, TaskCfg, TaskWorld

FALL_PITCH = 0.8          # rad: past this the episode ends
CONTROL_DT = 0.01         # 100 Hz, the firmware's balance loop


@dataclass
class RobotState:
    """All tensors are (N,) unless noted. Angles in rad, pitch + = leaning forward, yaw + = left."""
    pitch: torch.Tensor
    pitch_rate: torch.Tensor
    yaw: torch.Tensor
    yaw_rate: torch.Tensor
    wheel_pos: torch.Tensor      # (N, 2) [left, right] joint angle
    wheel_vel: torch.Tensor      # (N, 2) joint speed, relative to the body
    pos: torch.Tensor            # (N, 2) in the environment's frame
    v_fwd: torch.Tensor          # forward speed of the axle


class ImuModel:
    """MPU6050 after the firmware's filter: a per-episode mounting bias plus a little noise."""

    def __init__(self, num_envs: int, device, randomize: bool = True):
        self.device, self.randomize = device, randomize
        self.bias = torch.zeros(num_envs, device=device)

    def reset(self, env_ids, level: float = 1.0):
        self.bias[env_ids] = (torch.rand(len(env_ids), device=self.device) * 2 - 1) * 0.02 * level if self.randomize else 0.0

    def __call__(self, s: RobotState):
        if not self.randomize:
            return s.pitch, s.pitch_rate, s.yaw_rate
        n = lambda x, sd: x + torch.randn_like(x) * sd
        return n(s.pitch, 0.003) + self.bias, n(s.pitch_rate, 0.02), n(s.yaw_rate, 0.02)


# ====================================================================== balance (state only, 100 Hz)
@dataclass
class RewardCfg:
    """Balance reward = alive + tracking (two widths per command) - penalties; -fall on a fall. Every number is a knob.

    A tracking term is exp(-(error / sigma)^2): worth `w` at zero error and almost nothing beyond ~2 sigma. A narrow
    sigma alone gives no signal when the error is large (a policy 0.3 m/s off scores ~0 with sigma 0.15), so v2 adds a
    wide term that always has a slope and keeps a narrow one for precision. Penalties are weight * quantity^2.
    The defaults are `legacy`: exactly the reward the project started with."""
    alive: float = 0.2
    v_w: float = 1.0
    v_sigma: float = 0.15              # m/s
    v_w2: float = 0.0
    v_sigma2: float = 0.05
    yaw_w: float = 0.5
    yaw_sigma: float = 0.6             # rad/s
    yaw_w2: float = 0.0
    yaw_sigma2: float = 0.2
    pitch: float = 1.0                 # * pitch^2 [rad]
    pitch_rate: float = 0.02           # * rad/s ^2
    action_rate: float = 0.05          # * |a_t - a_t-1|^2
    action: float = 0.01               # * |a_t|^2
    fall: float = -20.0

    @classmethod
    def v2(cls):
        return cls(alive=0.2, v_w=0.8, v_sigma=0.30, v_w2=0.6, v_sigma2=0.08, yaw_w=0.4, yaw_sigma=0.9, yaw_w2=0.3, yaw_sigma2=0.3,
                   pitch=2.0, pitch_rate=0.03)

    @classmethod
    def named(cls, name: str):
        if name not in ("legacy", "v2"):
            raise ValueError(f"unknown reward '{name}': use legacy or v2")
        return cls() if name == "legacy" else cls.v2()


CRITIC_DIM = 20     # size of BalanceLogic.privileged()


@dataclass
class BalanceCfg:
    v_cmd_max: float = 0.4               # m/s
    yaw_cmd_max: float = 2.0             # rad/s
    command_seconds: tuple = (2.0, 5.0)  # a new command this often
    push_newtons: float = 0.6            # random shoves up to this, 0.2 s long
    push_every_s: float = 4.0
    episode_s: float = 10.0
    randomize: bool = True
    obs_dim: int = 9
    act_dim: int = 2
    reward: RewardCfg = field(default_factory=RewardCfg)


class BalanceLogic:
    """Observation (9): pitch, pitch rate, yaw rate, left and right wheel speed (from the slot sensors),
    speed command, turn command, previous action (2). Action (2): left and right motor duty in [-1, 1]."""

    def __init__(self, p: RobotParams, cfg: BalanceCfg, num_envs: int, device):
        self.p, self.cfg, self.n, self.device = p, cfg, num_envs, device
        self.motor = TTMotor(p, num_envs, device, CONTROL_DT, randomize=cfg.randomize)
        self.encoder = SlotEncoder(p.encoder_edges_per_rev, num_envs, device, CONTROL_DT)
        self.imu = ImuModel(num_envs, device, cfg.randomize)
        z = lambda *s: torch.zeros(*s, device=device)
        self.v_cmd, self.yaw_cmd, self.cmd_timer = z(num_envs), z(num_envs), z(num_envs)
        self.prev_action, self.action = z(num_envs, 2), z(num_envs, 2)
        self.wheel_speed = z(num_envs, 2)
        self.push, self.push_timer, self.push_left = z(num_envs), z(num_envs), z(num_envs)   # shove force [N]
        self.level = 1.0

    def reset(self, env_ids, wheel_pos: torch.Tensor):
        self.motor.reset(env_ids, self.level)
        self.encoder.reset(env_ids, wheel_pos)
        self.imu.reset(env_ids, self.level)
        self.prev_action[env_ids] = 0.0
        self.action[env_ids] = 0.0
        self.wheel_speed[env_ids] = 0.0
        self.cmd_timer[env_ids] = 0.0
        self.v_cmd[env_ids] = 0.0
        self.yaw_cmd[env_ids] = 0.0
        self.push_timer[env_ids] = self.cfg.push_every_s * (0.5 + torch.rand(len(env_ids), device=self.device))
        self.push[env_ids] = 0.0
        self.push_left[env_ids] = 0.0

    def pre_step(self, action: torch.Tensor):
        """Once per control step, before the physics."""
        self.prev_action = self.action
        self.action = action.clamp(-1.0, 1.0)
        self.motor.command(self.action)
        c = self.cfg
        # commands
        self.cmd_timer -= CONTROL_DT
        new = self.cmd_timer <= 0
        if new.any():
            k = int(new.sum())
            r = lambda: torch.rand(k, device=self.device)
            still = r() < 0.25
            self.v_cmd[new] = torch.where(still, torch.zeros(k, device=self.device), (r() * 2 - 1) * c.v_cmd_max * self.level)
            self.yaw_cmd[new] = torch.where(still, torch.zeros(k, device=self.device), (r() * 2 - 1) * c.yaw_cmd_max * self.level)
            self.cmd_timer[new] = c.command_seconds[0] + r() * (c.command_seconds[1] - c.command_seconds[0])
        # shoves: a force at the centre of mass along the robot's forward axis, 0.2 s long
        self.push_timer -= CONTROL_DT
        start = self.push_timer <= 0
        if start.any():
            k = int(start.sum())
            self.push[start] = (torch.rand(k, device=self.device) * 2 - 1) * c.push_newtons * self.level
            self.push_timer[start] = c.push_every_s * (0.5 + torch.rand(k, device=self.device))
        self.push_left = torch.where(start, torch.full_like(self.push_left, 0.2), self.push_left - CONTROL_DT)
        self.push = torch.where(self.push_left > 0, self.push, torch.zeros_like(self.push))

    def torque(self, wheel_vel: torch.Tensor) -> torch.Tensor:
        """Every physics step."""
        return self.motor.torque(wheel_vel)

    def observe(self, s: RobotState) -> torch.Tensor:
        self.wheel_speed = self.encoder.update(s.wheel_pos, self.motor.duty)
        pitch, pitch_rate, yaw_rate = self.imu(s)
        return torch.cat([
            pitch.unsqueeze(1), pitch_rate.unsqueeze(1) * 0.2, yaw_rate.unsqueeze(1) * 0.2, self.wheel_speed / 20.0,
            self.v_cmd.unsqueeze(1) / self.cfg.v_cmd_max, self.yaw_cmd.unsqueeze(1) / self.cfg.yaw_cmd_max, self.action,
        ], dim=1)

    def privileged(self, s: RobotState) -> torch.Tensor:
        """What only the simulator knows (CRITIC_DIM numbers, no noise): true state, the current shove and the hidden
        randomisation (motor strength, delay, friction, battery sag, IMU bias). The critic sees it, the policy never does,
        so it costs nothing on the robot (an 'asymmetric actor-critic', Pinto et al. 2017)."""
        c, m = self.cfg, self.motor
        col = lambda x: x.unsqueeze(1)
        fric0 = max(self.p.motor_dead_band * self.p.stall_torque, 1e-9)
        return torch.cat([
            col(s.pitch), col(s.pitch_rate) * 0.2, col(s.yaw_rate) * 0.2, col(s.v_fwd) / c.v_cmd_max, s.wheel_vel / 20.0,
            col(self.v_cmd) / c.v_cmd_max, col(self.yaw_cmd) / c.yaw_cmd_max, self.action, self.prev_action,
            col(self.push) / max(c.push_newtons, 1e-6), m.strength, col(m.delay.float() / max(m.max_delay, 1)),
            col(self.imu.bias) / 0.02, m.sag, m.friction / fric0,
        ], dim=1)

    def reward_done(self, s: RobotState):
        r = self.cfg.reward
        fallen = s.pitch.abs() > FALL_PITCH
        v_err, yaw_err = s.v_fwd - self.v_cmd, s.yaw_rate - self.yaw_cmd
        track = (r.v_w * torch.exp(-(v_err / r.v_sigma) ** 2) + r.v_w2 * torch.exp(-(v_err / r.v_sigma2) ** 2)
                 + r.yaw_w * torch.exp(-(yaw_err / r.yaw_sigma) ** 2) + r.yaw_w2 * torch.exp(-(yaw_err / r.yaw_sigma2) ** 2))
        rew = (r.alive + track - r.pitch * s.pitch ** 2 - r.pitch_rate * s.pitch_rate ** 2
               - r.action_rate * (self.action - self.prev_action).square().sum(dim=1) - r.action * self.action.square().sum(dim=1))
        rew = torch.where(fallen, torch.full_like(rew, r.fall), rew)
        return rew, fallen, {"v_err": v_err.abs(), "yaw_err": yaw_err.abs()}


# ====================================================================== camera tasks (10 Hz on top of the balance loop)
@dataclass
class VisionCfg:
    task: TaskCfg = field(default_factory=TaskCfg)
    image_hw: tuple = (60, 80)           # what the policy gets (the ESP32-CAM's QQVGA 160x120, halved)
    grayscale: bool = False
    control_per_policy_step: int = 10    # balance loop runs 10x per camera-policy step: 100 Hz under 10 Hz
    episode_s: float = 30.0
    randomize: bool = True
    low_level: str = "pid"               # "pid", or the path of a balance policy exported by scripts/train.py (.pt)
    gains: BalanceGains = field(default_factory=BalanceGains)
    state_dim: int = 13
    act_dim: int = 2


class LowLevel:
    """The 100 Hz layer under the camera policy: the PID controller or a trained balance policy."""

    def __init__(self, p: RobotParams, cfg: VisionCfg, num_envs: int, device):
        self.kind = cfg.low_level
        self.p = p
        if self.kind == "pid":
            self.pid = BalanceController(p, num_envs, device, CONTROL_DT, cfg.gains)
        else:
            self.policy = torch.jit.load(self.kind, map_location=device).eval()
            self.prev = torch.zeros(num_envs, 2, device=device)
            self.v_scale, self.yaw_scale = BalanceCfg.v_cmd_max, BalanceCfg.yaw_cmd_max

    def reset(self, env_ids):
        if self.kind == "pid":
            self.pid.reset(env_ids)
        else:
            self.prev[env_ids] = 0.0

    @torch.no_grad()
    def __call__(self, pitch, pitch_rate, yaw_rate, wheel_speed, v_cmd, yaw_cmd) -> torch.Tensor:
        if self.kind == "pid":
            return self.pid(pitch, pitch_rate, yaw_rate, wheel_speed, v_cmd, yaw_cmd)
        obs = torch.cat([pitch.unsqueeze(1), pitch_rate.unsqueeze(1) * 0.2, yaw_rate.unsqueeze(1) * 0.2, wheel_speed / 20.0,
                         (v_cmd / self.v_scale).unsqueeze(1), (yaw_cmd / self.yaw_scale).unsqueeze(1), self.prev], dim=1)
        self.prev = self.policy(obs).clamp(-1.0, 1.0)
        return self.prev


class VisionLogic:
    """Observation: {"image": (N, H, W, C) in [0, 1], "state": (N, 13)}.
    state = pitch, pitch rate, yaw rate, forward speed from the encoders, sonar range, previous action (2),
            goal forward/left (only the 'avoid' task, else 0), task one-hot (4).
    Action (2): speed command and turn command in [-1, 1] (x v_max, x yaw_max)."""

    def __init__(self, p: RobotParams, cfg: VisionCfg, num_envs: int, device):
        self.p, self.cfg, self.n, self.device = p, cfg, num_envs, device
        self.world = TaskWorld(cfg.task, num_envs, device)
        self.motor = TTMotor(p, num_envs, device, CONTROL_DT, randomize=cfg.randomize)
        self.encoder = SlotEncoder(p.encoder_edges_per_rev, num_envs, device, CONTROL_DT)
        self.imu = ImuModel(num_envs, device, cfg.randomize)
        self.low = LowLevel(p, cfg, num_envs, device)
        self.fx = Esp32CamFX(num_envs, cfg.image_hw[0], cfg.image_hw[1], device, randomize=cfg.randomize)
        z = lambda *s: torch.zeros(*s, device=device)
        self.action, self.prev_action = z(num_envs, 2), z(num_envs, 2)
        self.wheel_speed = z(num_envs, 2)
        self.sonar = torch.full((num_envs,), p.ultrasonic_max_range, device=device)
        self.level = 1.0
        self.task_onehot = torch.nn.functional.one_hot(self.world.task_id, len(TASKS)).float()

    def reset(self, env_ids, wheel_pos: torch.Tensor) -> torch.Tensor:
        """Returns the robot start pose (x, y, yaw) for env_ids in the environment frame."""
        self.motor.reset(env_ids, self.level)
        self.encoder.reset(env_ids, wheel_pos)
        self.imu.reset(env_ids, self.level)
        self.low.reset(env_ids)
        self.fx.reset(env_ids, self.level)
        self.action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.wheel_speed[env_ids] = 0.0
        return self.world.reset(env_ids, self.level)

    def pre_step(self, action: torch.Tensor):
        self.prev_action = self.action
        self.action = action.clamp(-1.0, 1.0)

    def control(self, s: RobotState):
        """Once per control step (100 Hz): read the sensors, run the balance layer, command the motors."""
        self.wheel_speed = self.encoder.update(s.wheel_pos, self.motor.duty)
        pitch, pitch_rate, yaw_rate = self.imu(s)
        t = self.cfg.task
        duty = self.low(pitch, pitch_rate, yaw_rate, self.wheel_speed, self.action[:, 0] * t.v_max, self.action[:, 1] * t.yaw_max)
        self.motor.command(duty)

    def torque(self, wheel_vel: torch.Tensor) -> torch.Tensor:
        return self.motor.torque(wheel_vel)

    def post_step(self, s: RobotState):
        fallen = s.pitch.abs() > FALL_PITCH
        return self.world.step(s.pos, s.yaw, fallen, self.action, self.prev_action)

    def observe(self, s: RobotState, image: torch.Tensor) -> dict:
        """image: the simulator's clean camera frame, (N, H, W, 3) in [0, 1]."""
        p = self.p
        img = self.fx(image)
        if self.cfg.grayscale:
            img = (img * torch.tensor([0.299, 0.587, 0.114], device=self.device)).sum(-1, keepdim=True)
        self.sonar = self.world.ultrasonic(s.pos, s.yaw, p.ultrasonic_max_range, p.ultrasonic_cone, p.ultrasonic_pos[0])
        sonar = self.sonar * (1 + 0.02 * torch.randn_like(self.sonar)) if self.cfg.randomize else self.sonar
        pitch, pitch_rate, yaw_rate = self.imu(s)
        v_enc = p.wheel_radius * (self.wheel_speed.mean(dim=1) + pitch_rate)
        state = torch.cat([
            pitch.unsqueeze(1), pitch_rate.unsqueeze(1) * 0.2, yaw_rate.unsqueeze(1) * 0.2, v_enc.unsqueeze(1) / 0.3,
            (sonar.clamp(max=2.0) / 2.0).unsqueeze(1), self.action, self.world.goal_vector(s.pos, s.yaw), self.task_onehot,
        ], dim=1)
        return {"image": img, "state": state}


def yaw_pitch_from_quat(q: torch.Tensor):
    """(w, x, y, z) world-from-body quaternion -> pitch (+ = leaning forward) and yaw, as the IMU would report."""
    w, x, y, z = q.unbind(-1)
    r20 = 2 * (x * z - w * y)
    r22 = 1 - 2 * (x * x + y * y)
    r10 = 2 * (x * y + w * z)
    r00 = 1 - 2 * (y * y + z * z)
    return torch.atan2(-r20, r22), torch.atan2(r10, r00)


def quat_from_yaw_pitch(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) for a yaw about z then a pitch about the body's y axis."""
    cy, sy, cp, sp = torch.cos(yaw / 2), torch.sin(yaw / 2), torch.cos(pitch / 2), torch.sin(pitch / 2)
    return torch.stack([cy * cp, -sy * sp, cy * sp, sy * cp], dim=-1)


assert math.isclose(CONTROL_DT, 0.01)
