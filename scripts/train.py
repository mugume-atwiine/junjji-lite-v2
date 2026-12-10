"""Train one policy type on one task.

    # on any laptop, no Isaac: a 2-minute check that everything runs
    python scripts/train.py --backend lite --task balance --model mlp --iters 150

    # in Isaac Lab (run with ./isaaclab.sh -p or the python that has isaaclab installed)
    python scripts/train.py --task balance --model mlp --iters 1500
    python scripts/train.py --task mixed --model cnn_gru --num_envs 256 --iters 3000

Output goes to runs/<task>_<model>_<seed>/: model_latest.pt, progress.csv, and for `--task balance --model mlp`
also balance_policy.pt, which the camera tasks can use as their low-level layer (--low_level runs/.../balance_policy.pt).
"""
import os

from common import ROOT, add_isaac_args, base_parser, launch, make_env

parser = base_parser(__doc__)
parser.add_argument("--model", default="mlp", help="mlp | mlp_gru | cnn | cnn_gru | cnn_tiny")
parser.add_argument("--iters", type=int, default=1000)
parser.add_argument("--rollout", type=int, default=None, help="steps per environment per update (default 24)")
parser.add_argument("--critic", choices=("privileged", "shared"), default="privileged",
                    help="privileged: separate critic that sees the simulator's true state (lite and mujoco back ends); shared: a head on the actor's trunk")
parser.add_argument("--no_reward_norm", action="store_true", help="do not divide rewards by the running std of the discounted return")
parser.add_argument("--init_std", type=float, default=0.5, help="starting exploration noise (action units; the action range is -1..1)")
parser.add_argument("--lr", type=float, default=None, help="starting learning rate (it adapts to keep the KL near --desired_kl)")
parser.add_argument("--desired_kl", type=float, default=None)
parser.add_argument("--entropy", type=float, default=None)
parser.add_argument("--resume", default=None, help="checkpoint to continue from")
parser.add_argument("--start_level", type=float, default=0.0, help="curriculum level to start at (0 easy .. 1 full)")
parser.add_argument("--run", default=None, help="name of the output folder under runs/")
add_isaac_args(parser)
args = parser.parse_args()
app = launch(args)

import torch  # noqa: E402

from junji_lite2.models import ActorCritic, export_torchscript, load_checkpoint, obs_spec_of  # noqa: E402
from junji_lite2.ppo import PPOCfg, train  # noqa: E402

env = make_env(args)
spec, act_dim = obs_spec_of(env, privileged=args.critic == "privileged")
if args.resume:
    model, ck = load_checkpoint(args.resume, env.unwrapped.device if hasattr(env, "unwrapped") else env.device)
    args.start_level = max(args.start_level, ck.get("level", 0.0))
else:
    model = ActorCritic(args.model, spec, act_dim, init_std=args.init_std)
cam = args.task != "balance"
cfg = PPOCfg(rollout=args.rollout or 24, gamma=0.98 if cam else 0.99, start_level=args.start_level, normalize_rewards=not args.no_reward_norm)
for k in ("lr", "desired_kl", "entropy"):
    if getattr(args, k) is not None:
        setattr(cfg, "target_kl" if k == "desired_kl" else k, getattr(args, k))
run = args.run or f"{args.task}_{model.name}_{args.backend}_s{args.seed}"
log_dir = os.path.join(ROOT, "runs", run)
base = getattr(env, "unwrapped", env)
print(f"task {args.task} | model {model.name} ({model.num_parameters():,} weights) | {base.num_envs} envs on {base.device} | -> {log_dir}")
train(env, model, cfg, args.iters, log_dir)
if model.name == "mlp" and not cam:
    export_torchscript(model, os.path.join(log_dir, "balance_policy.pt"))
    model.to(base.device)
    print("exported", os.path.join(log_dir, "balance_policy.pt"))
env.close()
if app is not None:
    app.close()
