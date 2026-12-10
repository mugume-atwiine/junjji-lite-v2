"""Does a balance policy actually FOLLOW the speed command? Holds a fixed command and prints the speed it reaches (MuJoCo).

    python scripts/check_tracking.py runs/my_run/model_latest.pt [another.pt ...]      # compared with the firmware PID

A policy can balance for 10 s (fell_% low) and still drive the wrong way or drift: the fall rate does not show it, this does.
Columns: mean forward speed [m/s] for commands 0, +0.2, -0.2 (the PID gives 0.00, +0.20, -0.20), and the wobble at +0.2.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from junji_lite2.core.balance import BalanceController
from junji_lite2.core.logic import CONTROL_DT, BalanceCfg, RewardCfg
from junji_lite2.core.mujoco_sim import MujocoBalanceEnv
from junji_lite2.models import load_checkpoint
from junji_lite2.ppo import PolicyRunner

def run(name, vcmd, n=12, steps=600):
    env = MujocoBalanceEnv(n, cfg=BalanceCfg(reward=RewardCfg.v2()), seed=3); env.level = 0.5
    obs = env.reset()[0]["policy"]; done = torch.ones(n, dtype=torch.bool)
    if name == "pid":
        ctl = BalanceController(env.p, n, "cpu", CONTROL_DT)
        pol = lambda o, d: (ctl.reset(d.nonzero().squeeze(-1)) if d.any() else None, ctl(o[:,0], o[:,1]/0.2, o[:,2]/0.2, o[:,3:5]*20, o[:,5]*env.cfg.v_cmd_max, o[:,6]*env.cfg.yaw_cmd_max))[1]
    else:
        pol = PolicyRunner(load_checkpoint(name)[0], n, "cpu")
    vs, falls = [], 0
    for k in range(steps):
        env.logic.v_cmd[:] = vcmd; env.logic.yaw_cmd[:] = 0.0; env.logic.cmd_timer[:] = 5.0; env.logic.push[:] = 0.0; env.logic.push_timer[:] = 99.0
        o, _, term, trunc, _ = env.step(pol(obs, done)); obs = o["policy"]; done = term | trunc; falls += int(term.sum())
        if k >= 300: vs.append(env.phys.state().v_fwd.mean().item())
    v = torch.tensor(vs)
    return v.mean().item(), v.std().item(), falls


for label, name in [("PID", "pid")] + [(os.path.basename(os.path.dirname(a)) or a, a) for a in sys.argv[1:]]:
    row = [f"{run(name, vc)[0]:+.3f}" for vc in (0.0, 0.2, -0.2)]
    m, sd, f = run(name, 0.2)
    print(f"{label:28} command 0 / +0.2 / -0.2 m/s -> speed {' '.join(row)} | at +0.2: wobble std {sd:.3f}, falls {f}")
