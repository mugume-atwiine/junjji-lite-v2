"""Tests for the MuJoCo back end (CPU only, about 20 s):   python tests/test_mujoco.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from junji_lite2.core.balance import BalanceController  # noqa: E402
from junji_lite2.core.logic import CONTROL_DT, BalanceCfg  # noqa: E402
from junji_lite2.core.mujoco_sim import MujocoBalanceEnv  # noqa: E402


def run(policy, steps, level, n=8, seed=0):
    env = MujocoBalanceEnv(n, cfg=BalanceCfg(), seed=seed)
    env.level = level
    obs = env.reset()[0]["policy"]
    ctl = BalanceController(env.p, n, "cpu", CONTROL_DT)
    falls = ep = 0
    for _ in range(steps):
        a = torch.zeros(n, 2) if policy == "zero" else ctl(
            obs[:, 0], obs[:, 1] / 0.2, obs[:, 2] / 0.2, obs[:, 3:5] * 20, obs[:, 5] * env.cfg.v_cmd_max, obs[:, 6] * env.cfg.yaw_cmd_max)
        o, r, term, trunc, _ = env.step(a)
        obs = o["policy"]
        falls, ep = falls + int(term.sum()), ep + int((term | trunc).sum())
        done = (term | trunc).nonzero(as_tuple=False).squeeze(-1)
        if len(done):
            ctl.reset(done)
    return falls, ep, obs


def test_shapes_and_signs():
    env = MujocoBalanceEnv(4)
    obs = env.reset()[0]["policy"]
    assert obs.shape == (4, 9) and torch.isfinite(obs).all()
    s = env.phys.state()
    assert s.pitch.shape == (4,) and s.wheel_pos.shape == (4, 2) and s.pos.shape == (4, 2)
    assert (s.pitch.abs() < 0.2).all()      # starts almost upright


def test_motors_off_falls():
    falls, ep, _ = run("zero", 150, level=0.0)
    assert falls == ep and ep >= 8, (falls, ep)


def test_pid_stands_at_level_zero():
    falls, ep, _ = run("pid", 1000, level=0.0)
    assert ep >= 8 and falls == 0, (falls, ep)


def test_pid_mostly_stands_at_full_difficulty():
    falls, ep, _ = run("pid", 1000, level=1.0, n=16, seed=1)
    assert ep >= 16 and falls / ep <= 0.25, (falls, ep)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all passed")
