"""One evaluation loop for every kind of policy (trained checkpoint, scripted expert, vision-language-action model),
so all of them land in the same table with the same columns."""
from __future__ import annotations

import csv
import os
import time

import torch

from .core.tasks import TASKS


def true_state(base):
    """The simulator's true robot state (for the scripted expert only; policies never see it)."""
    return base.phys.state() if hasattr(base, "phys") else base._state()


def evaluate(env, act_fn, episodes: int, label: str, weights: int = 0, seed: int = 0) -> dict:
    """act_fn(policy_obs, done) -> actions (N, 2). Runs until `episodes` episodes have finished."""
    base = getattr(env, "unwrapped", env)
    n, dev = base.num_envs, base.device
    cam = hasattr(base, "image_shape")
    step_dt = base.logic.cfg.task.dt if cam else 0.01
    torch.manual_seed(seed)
    out = env.reset()
    obs = (out[0] if isinstance(out, tuple) else out)["policy"]
    done = torch.ones(n, device=dev)
    ep_ret, ep_len = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    stats = {k: [] for k in ("return", "seconds", "fell", "collided", "lost_line", "task")}
    task_metrics = {k: [] for k in ("goals_reached", "line_metres", "follow_error_m")}
    errs, infer_ms, steps = {"v_err": 0.0, "yaw_err": 0.0}, 0.0, 0
    while len(stats["return"]) < episodes:
        t0 = time.perf_counter()
        act = act_fn(obs, done)
        infer_ms += (time.perf_counter() - t0) * 1000
        o, rew, term, trunc, extras = env.step(act)
        obs = o["policy"]
        done = (term | trunc).float()
        ep_ret += rew
        ep_len += 1
        steps += 1
        if not cam:
            for k in errs:
                errs[k] += extras["metrics"][k].mean().item()
        ended = (term | trunc).nonzero(as_tuple=False).squeeze(-1)
        if len(ended) > 0:
            stats["return"] += ep_ret[ended].tolist()
            stats["seconds"] += (ep_len[ended] * step_dt).tolist()
            if cam:
                ev = extras["events"]
                stats["fell"] += ev["fallen"][ended].float().tolist()
                stats["collided"] += ev["collision"][ended].float().tolist()
                stats["lost_line"] += ev["lost_line"][ended].float().tolist()
                stats["task"] += extras["final_task"].tolist()
                for k in task_metrics:
                    task_metrics[k] += extras["final_metrics"][k].tolist()
            else:
                stats["fell"] += term[ended].float().tolist()
            ep_ret[ended] = 0.0
            ep_len[ended] = 0.0
    mean = lambda x: sum(x) / max(len(x), 1)
    row = {"policy": label, "weights": weights, "episodes": len(stats["return"]), "return": round(mean(stats["return"]), 1),
           "episode_s": round(mean(stats["seconds"]), 1), "fell_%": round(100 * mean(stats["fell"]), 1),
           "ms_per_step": round(infer_ms / steps, 2)}
    if cam:
        row["collided_%"] = round(100 * mean(stats["collided"]), 1)
        of = lambda values, task: [v for v, k in zip(values, stats["task"]) if TASKS[k] == task]
        for task in TASKS:
            if not of(stats["task"], task):
                continue
            if task in ("avoid", "goto"):
                row[f"{task}_goals"] = round(mean(of(task_metrics["goals_reached"], task)), 2)
            elif task == "line":
                row["line_m"] = round(mean(of(task_metrics["line_metres"], task)), 2)
                row["lost_line_%"] = round(100 * mean(of(stats["lost_line"], task)), 1)
            else:
                row["follow_err_m"] = round(mean(of(task_metrics["follow_error_m"], task)), 3)
    else:
        row["speed_err_m_s"] = round(errs["v_err"] / steps, 3)
        row["turn_err_rad_s"] = round(errs["yaw_err"] / steps, 3)
    return row


def write_table(rows: list, out: str, title: str, note: str):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(out + ".md", "w") as f:
        f.write(f"# {title}\n\n{note}\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n")
        f.write("\nepisode_s: mean seconds before the episode ended (a fall, a collision, a lost line, or the time limit). fell_% / collided_%: share of episodes that ended that way. "
                "*_goals: goals reached per episode. line_m: metres of line followed per episode. "
                "follow_err_m: mean distance error to the person. ms_per_step: time the policy takes for all environments at once.\n")
