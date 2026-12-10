"""The classic balance controller (what the PID sketch does), vectorised.

It is the low-level layer under the camera policies: the camera policy says "go this fast, turn this fast"
ten times a second, this keeps Junji upright 100 times a second. A trained balance policy can replace it
(see LowLevel in lowlevel.py).

    lean_ref = k_v * (v_cmd - v) + k_i * integral(v_cmd - v)       lean forward to speed up
    effort   = k_th * (pitch - lean_ref) + k_thd * pitch_rate
    left, right = effort -/+ turn,  turn = feed-forward + k_yaw * (yaw_cmd - yaw_rate) + k_yaw_i * integral
Signs: pitch + = leaning forward, effort + = wheels drive forward, yaw + = turning left.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .motor import dead_band_compensation
from .params import RobotParams


@dataclass
class BalanceGains:
    k_th: float = 8.0          # effort per rad of lean
    k_thd: float = 0.027       # effort per rad/s
    k_v: float = 0.48          # rad of lean per m/s of speed error
    k_i: float = 0.29        # rad of lean per m of accumulated speed error
    k_yaw: float = 0.068     # effort per rad/s of turn-rate error
    k_yaw_i: float = 0.61    # effort per rad of accumulated turn error
    lean_max: float = 0.20     # rad
    i_max: float = 0.4         # m
    v_filter: float = 0.11     # low-pass on the encoder speed (0..1 per step)
    accel_max: float = 0.4     # m/s^2: commands are ramped, a step in speed would tip the robot over
    yaw_accel_max: float = 8.0  # rad/s^2


class BalanceController:
    def __init__(self, p: RobotParams, num_envs: int, device, dt: float = 0.01, gains: BalanceGains | None = None):
        self.p, self.dt, self.g = p, dt, gains or BalanceGains()
        self.v = torch.zeros(num_envs, device=device)
        self.integral = torch.zeros(num_envs, device=device)
        self.yaw_integral = torch.zeros(num_envs, device=device)
        self.v_ref = torch.zeros(num_envs, device=device)
        self.yaw_ref = torch.zeros(num_envs, device=device)
        # duty difference that gives a turn rate with no load: the feed-forward part of the turn loop
        self.yaw_ff = p.track / (2 * p.wheel_radius) / p.no_load_speed

    def reset(self, env_ids):
        self.v[env_ids] = 0.0
        self.integral[env_ids] = 0.0
        self.yaw_integral[env_ids] = 0.0
        self.v_ref[env_ids] = 0.0
        self.yaw_ref[env_ids] = 0.0

    def __call__(self, pitch, pitch_rate, yaw_rate, wheel_speed, v_cmd, yaw_cmd) -> torch.Tensor:
        """wheel_speed: (N, 2) [left, right] from the encoders, rad/s. Returns duty (N, 2) [left, right]."""
        g = self.g
        v_meas = self.p.wheel_radius * (wheel_speed.mean(dim=1) + pitch_rate)       # wheels are measured on the body
        self.v += g.v_filter * (v_meas - self.v)
        dv, dy = g.accel_max * self.dt, g.yaw_accel_max * self.dt
        self.v_ref = self.v_ref + (v_cmd - self.v_ref).clamp(-dv, dv)
        self.yaw_ref = self.yaw_ref + (yaw_cmd - self.yaw_ref).clamp(-dy, dy)
        v_cmd, yaw_cmd = self.v_ref, self.yaw_ref
        err = v_cmd - self.v
        self.integral = (self.integral + err * self.dt).clamp(-g.i_max, g.i_max)
        lean_ref = (g.k_v * err + g.k_i * self.integral).clamp(-g.lean_max, g.lean_max)
        effort = g.k_th * (pitch - lean_ref) + g.k_thd * pitch_rate
        yaw_err = yaw_cmd - yaw_rate
        self.yaw_integral = (self.yaw_integral + yaw_err * self.dt).clamp(-0.4, 0.4)
        turn = self.yaw_ff * yaw_cmd + g.k_yaw * yaw_err + g.k_yaw_i * self.yaw_integral
        u = torch.stack([effort - turn, effort + turn], dim=1).clamp(-1.0, 1.0)
        return dead_band_compensation(u, self.p.motor_dead_band)
