"""What an ESP32-CAM does to a picture before a policy sees it.

The OV2640 over Wi-Fi is slow and rough: about 10 frames a second, 100-300 ms late, auto-exposure that hunts,
colour casts, sensor noise, JPEG blocks, and now and then a dropped frame. Policies trained on clean simulator
frames fail on the real stream, so every environment passes its frames through this first.
Input and output: float images in [0, 1], shape (N, H, W, 3).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class Esp32CamFX:
    def __init__(self, num_envs: int, height: int, width: int, device, max_latency_frames: int = 3, randomize: bool = True):
        self.n, self.h, self.w, self.device, self.randomize = num_envs, height, width, device, randomize
        self.max_lat = max_latency_frames
        self.buf = torch.zeros(num_envs, max_latency_frames + 1, height, width, 3, device=device)   # newest first
        self.lat = torch.ones(num_envs, dtype=torch.long, device=device)
        self.gain = torch.ones(num_envs, 1, 1, 1, device=device)
        self.tint = torch.ones(num_envs, 1, 1, 3, device=device)
        self.gamma = torch.ones(num_envs, 1, 1, 1, device=device)
        self.noise = torch.full((num_envs, 1, 1, 1), 0.01, device=device)
        self.jpeg = torch.zeros(num_envs, 1, 1, 1, device=device)
        self.fresh = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids, level: float = 1.0):
        n = len(env_ids)
        self.fresh[env_ids] = True
        if not self.randomize:
            self.lat[env_ids] = 1
            return
        u = lambda lo, hi, *s: torch.empty(n, *s, device=self.device).uniform_(lo, hi)
        k = level
        self.lat[env_ids] = torch.randint(1, 2 + int(round((self.max_lat - 1) * k)), (n,), device=self.device).clamp(max=self.max_lat)
        self.gain[env_ids] = 1 + k * (u(0.7, 1.35, 1, 1, 1) - 1)
        self.tint[env_ids] = 1 + k * (u(0.9, 1.1, 1, 1, 3) - 1)
        self.gamma[env_ids] = 1 + k * (u(0.8, 1.25, 1, 1, 1) - 1)
        self.noise[env_ids] = 0.005 + k * u(0.0, 0.03, 1, 1, 1)
        self.jpeg[env_ids] = k * u(0.0, 0.5, 1, 1, 1)

    def __call__(self, img: torch.Tensor, drop_prob: float = 0.05) -> torch.Tensor:
        x = img.clamp(0, 1)
        if self.randomize:
            x = (x * self.gain * self.tint).clamp(0, 1) ** self.gamma
            # JPEG look: blend each 8x8 block towards its mean (kills fine detail, makes blocks)
            c = x.permute(0, 3, 1, 2)
            blocks = F.interpolate(F.avg_pool2d(c, 8, ceil_mode=True), size=c.shape[-2:], mode="nearest")
            soft = F.avg_pool2d(c, 3, stride=1, padding=1)
            c = (1 - self.jpeg.permute(0, 3, 1, 2)) * c + self.jpeg.permute(0, 3, 1, 2) * (0.5 * blocks + 0.5 * soft)
            x = c.permute(0, 2, 3, 1)
            x = (x + torch.randn_like(x) * self.noise).clamp(0, 1)
            dropped = (torch.rand(self.n, device=self.device) < drop_prob) & ~self.fresh
            x = torch.where(dropped[:, None, None, None], self.buf[:, 0], x)
        # a brand-new episode fills the whole delay line, so the first frame is not black
        self.buf = torch.roll(self.buf, 1, dims=1)
        self.buf[:, 0] = x
        if self.fresh.any():
            self.buf[self.fresh] = x[self.fresh].unsqueeze(1)
            self.fresh[:] = False
        return self.buf[torch.arange(self.n, device=self.device), self.lat]
