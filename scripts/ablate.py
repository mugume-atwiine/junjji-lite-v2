"""Which of the PPO / reward / critic changes actually help? Train each variant FROM SCRATCH and score them the same way.

    python scripts/ablate.py --backend lite --iters 400 --seeds 0 1                 # every variant, 2 seeds (about 2 min per variant-seed pair)
    python scripts/ablate.py --backend lite --iters 400 --seeds 0 --variants A E    # just some
    python scripts/ablate.py --table                                                # only print the table from what is already done

Variants (each flag is one change from the project's original setup):
    A  legacy reward, critic shared with the actor, rewards not normalised        (the starting point)
    B  v2 reward                                                                   (A + wider tracking kernels, stronger pitch penalty)
    C  privileged critic                                                           (A + separate critic that sees the true state)
    D  reward normalisation                                                        (A + rewards divided by running return std)
    E  all of B, C and D
    F  B + C without D                                                             (v2 reward + privileged critic, rewards not normalised)
Every run uses the new KL-adaptive learning rate (the PPO trainer in ppo.py), so A is "the old reward and critic", not the old trainer.

Scores come from scripts/eval.py at full difficulty (level 1.0), which does not depend on the reward weights, so variants are comparable:
fell_% (lower is better), speed_err and turn_err (lower is better), and `frames to level 1.0` (how fast the curriculum was cleared; blank = never).
"""
import argparse
import ast
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
VARIANTS = {
    "A": ["--reward", "legacy", "--critic", "shared", "--no_reward_norm"],
    "B": ["--reward", "v2", "--critic", "shared", "--no_reward_norm"],
    "C": ["--reward", "legacy", "--critic", "privileged", "--no_reward_norm"],
    "D": ["--reward", "legacy", "--critic", "shared"],
    "E": ["--reward", "v2", "--critic", "privileged"],
    "F": ["--reward", "v2", "--critic", "privileged", "--no_reward_norm"],
}
FIELDS = ["backend", "variant", "seed", "iters", "frames", "level", "frames_to_level1", "fell_%", "speed_err_m_s", "turn_err_rad_s", "episode_s", "return"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--backend", choices=("lite", "mujoco"), default="lite")
parser.add_argument("--model", default="mlp")
parser.add_argument("--iters", type=int, default=400)
parser.add_argument("--seeds", type=int, nargs="+", default=[0])
parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--eval_episodes", type=int, default=128)
parser.add_argument("--table", action="store_true", help="only print the table")
args = parser.parse_args()
out_csv = os.path.join(ROOT, "results", f"ablation_{args.backend}_{args.model}.csv")
os.makedirs(os.path.dirname(out_csv), exist_ok=True)


def load():
    if not os.path.exists(out_csv):
        return []
    with open(out_csv) as f:
        return list(csv.DictReader(f))


def save(rows):
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def table(rows):
    print(f"\n{'variant':8}{'seeds':>6}{'level':>7}{'frames to lvl 1.0':>19}{'fell_%':>9}{'speed_err':>11}{'turn_err':>10}{'ep_s':>7}")
    for v in sorted({r["variant"] for r in rows}):
        rs = [r for r in rows if r["variant"] == v]
        f = lambda k: [float(r[k]) for r in rs if r[k] != ""]
        m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        reach = f("frames_to_level1")
        reach_s = f"{m(reach) / 1e6:.2f} M ({len(reach)}/{len(rs)})" if reach else f"never (0/{len(rs)})"
        print(f"{v:8}{len(rs):>6}{m(f('level')):>7.2f}{reach_s:>19}{m(f('fell_%')):>9.1f}{m(f('speed_err_m_s')):>11.3f}{m(f('turn_err_rad_s')):>10.3f}{m(f('episode_s')):>7.1f}")
    print("(level, fell_%, errors: mean over seeds; fell_% / errors are from the final policy at level 1.0)")


rows = load()
if not args.table:
    for seed in args.seeds:
        for v in args.variants:
            if any(r["variant"] == v and r["seed"] == str(seed) and r["iters"] == str(args.iters) for r in rows):
                print(f"skip {v} seed {seed}: already done")
                continue
            run = f"abl_{args.backend}_{args.model}_{v}_s{seed}"
            cmd = [PY, os.path.join(ROOT, "scripts", "train.py"), "--backend", args.backend, "--task", "balance", "--model", args.model,
                   "--iters", str(args.iters), "--seed", str(seed), "--run", run] + VARIANTS[v]
            if args.num_envs:
                cmd += ["--num_envs", str(args.num_envs)]
            print(f"== train {v} seed {seed}", flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, cwd=ROOT)
            ckpt = os.path.join("runs", run, "model_latest.pt")
            cmd = [PY, os.path.join(ROOT, "scripts", "eval.py"), "--backend", args.backend, "--task", "balance", "--episodes", str(args.eval_episodes),
                   "--seed", str(seed + 100), "--policies", ckpt]
            if args.num_envs:
                cmd += ["--num_envs", str(args.num_envs)]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT).stdout
            ev = [ast.literal_eval(l) for l in res.splitlines() if l.startswith("{")][-1]
            with open(os.path.join(ROOT, "runs", run, "progress.csv")) as f:
                prog = list(csv.DictReader(f))
            reach = next((r["frames"] for r in prog if float(r["level"]) >= 1.0), "")
            rows.append({"backend": args.backend, "variant": v, "seed": seed, "iters": args.iters, "frames": prog[-1]["frames"], "level": prog[-1]["level"],
                         "frames_to_level1": reach, "fell_%": ev["fell_%"], "speed_err_m_s": ev["speed_err_m_s"], "turn_err_rad_s": ev["turn_err_rad_s"],
                         "episode_s": ev["episode_s"], "return": ev["return"]})
            save(rows)
            print(f"   level {prog[-1]['level']} | fell {ev['fell_%']}% | speed_err {ev['speed_err_m_s']} | turn_err {ev['turn_err_rad_s']}", flush=True)
table(rows)
