"""Watch Junji balance in MuJoCo: a live 3D window, or a saved video. CPU only, no Isaac.

    python scripts/view.py                                   # live window, the firmware PID, full difficulty
    python scripts/view.py --policy runs/balance_mlp_mujoco_ft/model_latest.pt     # watch a trained policy
    python scripts/view.py --level 0                         # calm: no shoves, gentle commands
    python scripts/view.py --video junji.gif --seconds 12    # no window: save an animation (.gif)
    python scripts/view.py --cmd 0.2 --camera fixed          # hold "drive forward 0.2 m/s" and watch where it really goes

In the live window:
    left-drag = turn the camera | right-drag = move it | scroll = zoom | close the window (or Ctrl+C in the terminal) = quit
    SHOVE THE ROBOT: double-click it to select, then Ctrl + right-drag (pulls) or Ctrl + left-drag (twists).
    The robot restarts by itself when it falls (the console prints "fell").
The robot is driven by random speed / turn commands, like in training, plus random shoves at level > 0.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--policy", default="pid", help="'pid' (the firmware controller), 'zero' (motors off) or a model_latest.pt path")
parser.add_argument("--level", type=float, default=1.0, help="difficulty 0..1: 0 = gentle, 1 = full randomisation and shoves")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--no_randomize", action="store_true", help="always the nominal robot")
parser.add_argument("--speed", type=float, default=1.0, help="live window: 1 = real time, 0.5 = slow motion")
parser.add_argument("--cmd", type=float, default=None, help="hold this speed command [m/s] (no shoves, no turning): does the policy follow it?")
parser.add_argument("--camera", choices=("follow", "fixed"), default="follow", help="follow = the camera tracks the robot; fixed = it stays put, so you see the robot travel")
parser.add_argument("--video", default=None, help="save an animation instead of opening a window, e.g. junji.gif")
parser.add_argument("--seconds", type=float, default=12.0, help="length of the video")
args = parser.parse_args()
if args.video and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco  # noqa: E402
import torch  # noqa: E402

from junji_lite2.core.balance import BalanceController  # noqa: E402
from junji_lite2.core.logic import CONTROL_DT, BalanceCfg  # noqa: E402
from junji_lite2.core.mujoco_sim import MujocoBalanceEnv  # noqa: E402

env = MujocoBalanceEnv(1, "cpu", BalanceCfg(randomize=not args.no_randomize), seed=args.seed, look=True)
env.level = args.level
env.phys.external_force = True
m, d = env.phys.models[0], env.phys.datas[0]

if args.policy == "pid":
    ctl = BalanceController(env.p, 1, "cpu", CONTROL_DT)
    vmax, ymax = env.cfg.v_cmd_max, env.cfg.yaw_cmd_max

    def policy(obs, done):
        if done.any():
            ctl.reset(done.nonzero(as_tuple=False).squeeze(-1))
        return ctl(obs[:, 0], obs[:, 1] / 0.2, obs[:, 2] / 0.2, obs[:, 3:5] * 20.0, obs[:, 5] * vmax, obs[:, 6] * ymax)
elif args.policy == "zero":
    def policy(obs, done):
        return torch.zeros(1, 2)
else:
    from junji_lite2.models import load_checkpoint
    from junji_lite2.ppo import PolicyRunner
    model, _ = load_checkpoint(args.policy, torch.device("cpu"))
    policy = PolicyRunner(model, 1, torch.device("cpu"))

obs = env.reset()[0]["policy"]
done = torch.ones(1, dtype=torch.bool)
falls = 0


def tick():
    """One control step (10 ms of robot time)."""
    global obs, done, falls
    if args.cmd is not None:
        env.logic.v_cmd[:], env.logic.yaw_cmd[:], env.logic.cmd_timer[:] = args.cmd, 0.0, 5.0
        env.logic.push[:], env.logic.push_timer[:] = 0.0, 99.0
    o, _, term, trunc, _ = env.step(policy(obs, done))
    obs, done = o["policy"], term | trunc
    if term.any():
        falls += 1
        print(f"fell (#{falls}) - restarting")


def camera():
    cam = mujoco.MjvCamera()
    if args.camera == "fixed":
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.4, 0.0, 0.12]
        cam.distance, cam.azimuth, cam.elevation = 2.6, 90.0, -12.0
        return cam
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.phys.base
    cam.distance, cam.azimuth, cam.elevation = 0.75, 140.0, -16.0
    return cam


if args.video:
    from PIL import Image
    renderer = mujoco.Renderer(m, 240, 320)
    cam, frames, every = camera(), [], 5          # one picture per 5 control steps = 20 pictures per second
    for k in range(int(args.seconds / CONTROL_DT)):
        tick()
        if k % every == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    frames[0].save(args.video, save_all=True, append_images=frames[1:], duration=int(1000 * CONTROL_DT * every), loop=0, optimize=True)
    print(f"saved {args.video}: {len(frames)} frames, {args.seconds:.0f} s of robot time, {falls} fall(s)")
else:
    import mujoco.viewer
    print(__doc__.split("In the live window:")[1].split("The robot is driven")[0].rstrip())
    with mujoco.viewer.launch_passive(m, d) as v:
        c = camera()
        v.cam.type, v.cam.trackbodyid = c.type, c.trackbodyid
        v.cam.lookat[:] = c.lookat
        v.cam.distance, v.cam.azimuth, v.cam.elevation = c.distance, c.azimuth, c.elevation
        t_next = time.perf_counter()
        while v.is_running():
            tick()
            v.sync()
            t_next += CONTROL_DT / args.speed
            time.sleep(max(0.0, t_next - time.perf_counter()))
