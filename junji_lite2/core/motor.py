"""TT 1:48 gear motor driven by a ZK-5AD, as the firmware drives it.

    duty in [-1, 1]  ->  volts = duty * max_volts (the firmware caps the PWM at 9.6 V whatever the battery holds)
    motor torque     =  kt * (volts - omega / w0_per_volt)          (straight torque-speed line)
    gearbox friction =  what makes the dead band: below ~18 % duty the wheel does not move

Randomised per episode: strength of each motor, friction, battery sag, and a 0-30 ms command delay
(the delay also stands in for gearbox backlash, which is not modelled as geometry).
Pure torch, no simulator imports: Isaac Lab, the torch 'lite' simulator and the MuJoCo check all use this file.
"""
from __future__ import annotations

import torch

from .params import RobotParams


class TTMotor:
    def __init__(self, p: RobotParams, num_envs: int, device, control_dt: float = 0.01, max_delay_steps: int = 3,
                 randomize: bool = True):
        self.p, self.n, self.device, self.dt = p, num_envs, device, control_dt
        self.randomize = randomize
        self.max_delay = max_delay_steps
        self.buf = torch.zeros(num_envs, max_delay_steps + 1, 2, device=device)     # newest command first
        self.delay = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.strength = torch.ones(num_envs, 2, device=device)
        self.friction = torch.full((num_envs, 2), p.motor_dead_band * p.stall_torque, device=device)
        self.sag = torch.ones(num_envs, 1, device=device)
        self.duty = torch.zeros(num_envs, 2, device=device)                         # the command the motor sees now

    def reset(self, env_ids, level: float = 1.0):
        n = len(env_ids)
        self.buf[env_ids] = 0.0
        self.duty[env_ids] = 0.0
        nominal_friction = self.p.motor_dead_band * self.p.stall_torque
        if self.randomize:
            u = lambda lo, hi, shape: 1.0 + level * (torch.empty(shape, device=self.device).uniform_(lo, hi) - 1.0)
            self.strength[env_ids] = u(0.8, 1.15, (n, 2))
            self.friction[env_ids] = nominal_friction * u(0.6, 1.5, (n, 2))
            self.sag[env_ids] = u(0.9, 1.0, (n, 1))                                 # weak cells sag under load
            self.delay[env_ids] = torch.randint(0, int(round(self.max_delay * level)) + 1, (n,), device=self.device)
        else:
            self.strength[env_ids] = 1.0
            self.friction[env_ids] = nominal_friction
            self.sag[env_ids] = 1.0
            self.delay[env_ids] = min(1, self.max_delay)

    def command(self, duty: torch.Tensor):
        """Call once per control step (100 Hz) with the new duty command."""
        self.buf = torch.roll(self.buf, 1, dims=1)
        self.buf[:, 0] = duty.clamp(-1.0, 1.0)
        self.duty = self.buf[torch.arange(self.n, device=self.device), self.delay]

    def torque(self, omega: torch.Tensor) -> torch.Tensor:
        """Call every physics step. omega: wheel speed relative to the body [rad/s], shape (N, 2). Returns N*m."""
        p = self.p
        volts = self.duty * p.motor_max_volts * self.sag
        tau_m = self.strength * p.motor_kt_per_volt * (volts - omega / p.motor_w0_per_volt)
        tau_m = tau_m.clamp(-p.stall_torque * 1.2, p.stall_torque * 1.2)
        # gearbox friction: sticks when the wheel is still, drags when it turns
        w_eps = 0.4
        still = torch.exp(-(omega / w_eps) ** 2)
        stuck = torch.sign(tau_m) * (tau_m.abs() - self.friction).clamp(min=0.0)
        moving = tau_m - self.friction * torch.tanh(omega / w_eps)
        return still * stuck + (1.0 - still) * moving


def dead_band_compensation(u: torch.Tensor, dead_band: float, eps: float = 0.02) -> torch.Tensor:
    """What the firmware does: jump over the dead band so small corrections still move the wheel.
    u is the wanted effort in [-1, 1]; returns the duty to send."""
    mag = u.abs()
    out = torch.sign(u) * (dead_band + (1.0 - dead_band) * mag)
    return torch.where(mag < eps, u * (dead_band / eps), out).clamp(-1.0, 1.0)
