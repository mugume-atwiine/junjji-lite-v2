"""Score several policies on the same task and write one comparison table.

    python scripts/eval.py --backend lite --task mixed --policies expert zero runs/mixed_cnn_lite_s0/model_latest.pt
    python scripts/eval.py --task balance --policies zero runs/balance_mlp_isaac_s0/model_latest.pt runs/balance_mlp_gru_isaac_s0/model_latest.pt

A policy is a checkpoint from train.py / train_bc.py, or one of:
    expert   the scripted driver that sees the true layout (camera tasks only): the score to beat
    zero     always outputs 0 (camera tasks: stand still; balance: motors off)
    random   uniform random actions
    pid      the firmware's PID balance controller (balance task only): the classic baseline to beat
Every policy gets the same seed, so the same arenas. Results go to results/<task>_<backend>.md and .csv.
Add --gui on Isaac to watch (use a small --num_envs).
"""
import os

from common import ROOT, add_isaac_args, base_parser, launch, make_env

parser = base_parser(__doc__)
parser.add_argument("--policies", nargs="+", required=True)
parser.add_argument("--episodes", type=int, default=200, help="finished episodes per policy")
parser.add_argument("--level", type=float, default=1.0, help="difficulty: 1 = full randomisation, obstacles and shoves")
parser.add_argument("--out", default=None)
add_isaac_args(parser)
args = parser.parse_args()
app = launch(args)

import torch  # noqa: E402

from junji_lite2.evaluate import evaluate, true_state, write_table  # noqa: E402
from junji_lite2.models import load_checkpoint  # noqa: E402
from junji_lite2.ppo import PolicyRunner  # noqa: E402

cam = args.task != "balance"
env = make_env(args)
base = getattr(env, "unwrapped", env)
n, dev = base.num_envs, base.device
base.level = args.level


def expert(obs, done):
    s = true_state(base)
    return base.world.expert(s.pos, s.yaw)


rows = []
for name in args.policies:
    weights = 0
    if name == "expert":
        if not cam:
            raise SystemExit("'expert' exists only for the camera tasks")
        fn, label = expert, "expert"
    elif name == "pid":
        if cam:
            raise SystemExit("'pid' is the balance task's baseline; on the camera tasks the PID already runs underneath every policy")
        from junji_lite2.core.balance import BalanceController
        from junji_lite2.core.logic import CONTROL_DT
        ctl = BalanceController(base.p, n, dev, CONTROL_DT)
        vmax, ymax = base.cfg.v_cmd_max, base.cfg.yaw_cmd_max

        def pid(obs, done):      # undo the observation scaling, then run the controller the firmware runs
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                ctl.reset(ids)
            return ctl(obs[:, 0], obs[:, 1] / 0.2, obs[:, 2] / 0.2, obs[:, 3:5] * 20.0, obs[:, 5] * vmax, obs[:, 6] * ymax)
        fn, label = pid, "pid (firmware)"
    elif name == "zero":
        fn, label = (lambda obs, done: torch.zeros(n, 2, device=dev)), "zero"
    elif name == "random":
        fn, label = (lambda obs, done: torch.rand(n, 2, device=dev) * 2 - 1), "random"
    else:
        model, _ = load_checkpoint(name, dev)
        fn, label, weights = PolicyRunner(model, n, dev), os.path.relpath(name, ROOT), model.num_parameters()
    rows.append(evaluate(env, fn, args.episodes, label, weights, args.seed))
    print(rows[-1])

out = args.out or os.path.join(ROOT, "results", f"{args.task}_{args.backend}")
write_table(rows, out, f"Junji Lite v2: {args.task} on the {args.backend} back end",
            f"{n} environments, level {args.level}, seed {args.seed}, {args.episodes}+ episodes per policy.")
print("wrote", out + ".md")
env.close()
if app is not None:
    app.close()
