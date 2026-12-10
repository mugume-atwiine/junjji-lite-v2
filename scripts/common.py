"""Shared by the scripts: command-line options and making an environment on either back end.

    --backend isaac   Isaac Lab on Isaac Sim (needs an RTX GPU). The real thing.
    --backend lite    the plain-torch simulator in junji_lite2/core/lite_sim.py. Runs on any laptop, for quick checks.
    --backend mujoco  MuJoCo physics on the real URDF (junji_lite2/core/mujoco_sim.py). Any laptop, CPU only. Balance task only for now.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

TASK_CHOICES = ("balance", "avoid", "goto", "line", "follow", "mixed")
ISAAC_IDS = {"balance": "Junji-Lite2-Balance-v0", "avoid": "Junji-Lite2-Vision-Avoid-v0", "goto": "Junji-Lite2-Vision-Goto-v0",
             "line": "Junji-Lite2-Vision-Line-v0", "follow": "Junji-Lite2-Vision-Follow-v0", "mixed": "Junji-Lite2-Vision-Mixed-v0"}


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--task", choices=TASK_CHOICES, default="balance")
    p.add_argument("--backend", choices=("isaac", "lite", "mujoco"), default="isaac")
    p.add_argument("--num_envs", type=int, default=None, help="default: 4096 balance / 256 camera on isaac, 256 / 64 on lite, 32 on mujoco")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--low_level", default="pid", help="camera tasks: 'pid' or the path of an exported balance policy (.pt)")
    p.add_argument("--image", type=int, nargs=2, default=None, metavar=("H", "W"), help="camera tasks: image size for the policy (default 60 80)")
    p.add_argument("--grayscale", action="store_true", help="camera tasks: give the policy a grey image instead of colour")
    p.add_argument("--no_randomize", action="store_true", help="turn off domain randomisation (for debugging)")
    p.add_argument("--reward", choices=("legacy", "v2"), default="v2", help="balance task, lite and mujoco back ends: the reward weights (core/logic.py RewardCfg)")
    return p


def launch(args, parser: argparse.ArgumentParser | None = None):
    """Start Isaac Sim when the back end is isaac. Must run before anything imports isaaclab.* or junji_lite2.isaac."""
    if args.backend != "isaac":
        return None
    from isaaclab.app import AppLauncher
    opts = {"headless": getattr(args, "headless", True), "enable_cameras": args.task != "balance"}
    if getattr(args, "device", None):
        opts["device"] = args.device
    return AppLauncher(opts).app


def make_env(args):
    """Returns an environment with the same interface on both back ends:
    reset() -> ({"policy": obs}, info); step(action) -> ({"policy": obs}, reward, terminated, truncated, info)."""
    import torch
    torch.manual_seed(args.seed)
    cam = args.task != "balance"
    if args.backend == "mujoco":
        if cam:
            raise SystemExit("the mujoco back end has only the balance task so far (camera tasks: use --backend lite or isaac)")
        from junji_lite2.core.logic import BalanceCfg, RewardCfg
        from junji_lite2.core.mujoco_sim import MujocoBalanceEnv
        cfg = BalanceCfg(randomize=not args.no_randomize, reward=RewardCfg.named(args.reward))
        return MujocoBalanceEnv(args.num_envs or 32, "cpu", cfg, seed=args.seed)
    if args.backend == "lite":
        from junji_lite2.core.lite_sim import LiteBalanceEnv, LiteVisionEnv
        from junji_lite2.core.logic import BalanceCfg, RewardCfg, VisionCfg
        from junji_lite2.core.tasks import TaskCfg
        dev = getattr(args, "device", None) or "cpu"
        if cam:
            cfg = VisionCfg(task=TaskCfg(task=args.task), randomize=not args.no_randomize, low_level=args.low_level, grayscale=args.grayscale)
            if args.image:
                cfg.image_hw = tuple(args.image)
            return LiteVisionEnv(args.num_envs or 64, dev, cfg)
        return LiteBalanceEnv(args.num_envs or 256, dev, BalanceCfg(randomize=not args.no_randomize, reward=RewardCfg.named(args.reward)))
    import gymnasium as gym
    import junji_lite2.isaac  # noqa: F401  (registers the Junji-Lite2-* environments)
    from isaaclab_tasks.utils import parse_env_cfg
    env_id = ISAAC_IDS[args.task]
    cfg = parse_env_cfg(env_id, device=getattr(args, "device", None) or "cuda:0", num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.logic.randomize = not args.no_randomize
    if cam:
        cfg.logic.low_level = args.low_level
        cfg.logic.grayscale = args.grayscale
        if args.image:
            cfg.logic.image_hw = tuple(args.image)
    return gym.make(env_id, cfg=cfg)


def add_isaac_args(p: argparse.ArgumentParser):
    p.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
    p.add_argument("--gui", dest="headless", action="store_false", help="isaac: open the viewer window (default: headless)")
    p.set_defaults(headless=True)
