"""Slot-disc wheel speed sensor (20 slots, both edges counted = 40 counts per wheel turn).

It cannot tell direction, so the firmware takes the sign from the motor command. Speed is the count over the
last `window` control steps (50 ms by default), which is coarse on purpose: this is what the real robot gets.
"""
from __future__ import annotations

import math

import torch


class SlotEncoder:
    def __init__(self, edges_per_rev: int, num_envs: int, device, control_dt: float = 0.01, window: int = 5):
        self.res = 2 * math.pi / edges_per_rev
        self.n, self.device, self.dt, self.window = num_envs, device, control_dt, window
        self.counts = torch.zeros(num_envs, window + 1, 2, device=device)      # newest first
        self.phase = torch.zeros(num_envs, 2, device=device)
        self.sign = torch.ones(num_envs, 2, device=device)
        self.distance = torch.zeros(num_envs, 2, device=device)                # signed counts, for odometry

    def reset(self, env_ids, wheel_angle: torch.Tensor):
        n = len(env_ids)
        self.phase[env_ids] = torch.rand(n, 2, device=self.device) * self.res  # where the first slot edge is
        c = torch.floor((wheel_angle + self.phase[env_ids]) / self.res)
        self.counts[env_ids] = c.unsqueeze(1)
        self.sign[env_ids] = 1.0
        self.distance[env_ids] = 0.0

    def update(self, wheel_angle: torch.Tensor, duty: torch.Tensor) -> torch.Tensor:
        """wheel_angle: joint position [rad] (N, 2); duty: the command, for the sign. Returns speed [rad/s] (N, 2)."""
        c = torch.floor((wheel_angle + self.phase) / self.res)
        self.counts = torch.roll(self.counts, 1, dims=1)
        self.counts[:, 0] = c
        self.sign = torch.where(duty.abs() > 0.05, torch.sign(duty), self.sign)
        pulses = (self.counts[:, 0] - self.counts[:, -1]).abs()
        self.distance += (self.counts[:, 0] - self.counts[:, 1]).abs() * self.sign
        return self.sign * pulses * self.res / (self.window * self.dt)
