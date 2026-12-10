"""Record demonstrations from the scripted expert (it sees the true layout; the recording holds only what the
robot's own sensors give). Use them to train any model by imitation (train_bc.py) or to fine-tune a
vision-language-action model on Junji's body and camera.

    python scripts/record_demos.py --backend lite --task mixed --steps 300 --out demos/mixed_lite
    python scripts/record_demos.py --task mixed --num_envs 64 --steps 600 --image 120 160 --out demos/mixed_isaac

Output: <out>/shard_000.npz ... each with arrays shaped (T, N, ...):
    image uint8 (T, N, H, W, C) | state float32 (T, N, 13) | action float32 (T, N, 2) = the expert's command
    done bool (T, N) = an episode started at this step | task int (N,) | plus instructions.json
While recording, the robot sometimes acts on a noisy command but the clean one is saved, so the data also
shows how to recover from mistakes.
"""
import json
import os

from common import add_isaac_args, base_parser, launch, make_env

parser = base_parser(__doc__)
parser.set_defaults(task="mixed")
parser.add_argument("--steps", type=int, default=300, help="policy steps to record (10 per second)")
parser.add_argument("--shard", type=int, default=100, help="steps per file")
parser.add_argument("--noise", type=float, default=0.3, help="size of the command noise used while driving")
parser.add_argument("--out", required=True)
add_isaac_args(parser)
args = parser.parse_args()
if args.task == "balance":
    raise SystemExit("demonstrations are for the camera tasks")
app = launch(args)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from junji_lite2.core.tasks import INSTRUCTIONS, TASKS  # noqa: E402

env = make_env(args)
base = getattr(env, "unwrapped", env)
n, dev = base.num_envs, base.device
os.makedirs(args.out, exist_ok=True)
json.dump({"tasks": list(TASKS), "instructions": INSTRUCTIONS, "rate_hz": 10, "action": ["speed / v_max", "turn / yaw_max"],
           "v_max": base.logic.cfg.task.v_max, "yaw_max": base.logic.cfg.task.yaw_max, "backend": args.backend},
          open(os.path.join(args.out, "instructions.json"), "w"), indent=2)

out = env.reset()
obs = (out[0] if isinstance(out, tuple) else out)["policy"]
done = torch.ones(n, dtype=torch.bool, device=dev)
buf = {k: [] for k in ("image", "state", "action", "done")}
shard = 0
for step in range(args.steps):
    s = base.phys.state() if args.backend == "lite" else base._state()
    expert = base.world.expert(s.pos, s.yaw)
    buf["image"].append((obs["image"] * 255).round().to(torch.uint8).cpu().numpy())
    buf["state"].append(obs["state"].cpu().numpy().astype(np.float32))
    buf["action"].append(expert.cpu().numpy().astype(np.float32))
    buf["done"].append(done.cpu().numpy())
    noisy = torch.rand(n, 1, device=dev) < 0.3
    act = torch.where(noisy, expert + args.noise * torch.randn_like(expert), expert).clamp(-1, 1)
    o, _, term, trunc, _ = env.step(act)
    obs, done = o["policy"], term | trunc
    if len(buf["image"]) == args.shard or step == args.steps - 1:
        path = os.path.join(args.out, f"shard_{shard:03d}.npz")
        np.savez_compressed(path, task=base.world.task_id.cpu().numpy(), **{k: np.stack(v) for k, v in buf.items()})
        print("wrote", path, np.stack(buf["image"]).shape)
        buf = {k: [] for k in buf}
        shard += 1
env.close()
if app is not None:
    app.close()
