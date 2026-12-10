"""A small PPO trainer that works with every model in models.py and with both back ends (Isaac Lab and lite).

It is deliberately one file with no RL-library dependency: Isaac Lab's bundled libraries change their config
format between releases, and comparing policy types is easier when the algorithm is held fixed and visible.
The balance task is also registered for Isaac Lab's own rsl_rl and skrl runners if you prefer those.

What is in it, and where it comes from:
    PPO (Schulman et al. 2017)   clipped surrogate objective, GAE, several epochs of minibatches per rollout, entropy bonus
    Rudin et al. 2021            short rollouts (24 steps) over many parallel robots; time-outs bootstrapped, not treated as failures;
                                 learning rate adapted so the policy's KL change per update stays near a target (/1.5 above 2x, *1.5
                                 below 0.5x, kept within 1e-5..1e-2); here the KL is computed exactly for the Gaussian policy, per minibatch
    Pinto et al. 2017            privileged critic input (asymmetric actor-critic, see models.py); separate actor and critic
    common practice              rewards divided by the running std of the discounted return (so the critic's targets are
                                 about unit size whatever the reward weights are); actor and critic clipped separately
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import asdict, dataclass

import torch

from .models import ActorCritic, as_obs, save_checkpoint


@dataclass
class PPOCfg:
    rollout: int = 24             # steps per environment per update (Rudin et al.: 24)
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-3              # the starting value; the adaptive rule below moves it within [lr_min, lr_max]
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    entropy: float = 0.005
    value_coef: float = 1.0
    max_grad_norm: float = 1.0
    target_kl: float = 0.01       # desired KL(old policy || new policy) per minibatch step: lr / 1.5 above 2x, lr * 1.5 below 0.5x
    normalize_rewards: bool = True
    freeze_norm: bool = False     # True: the actor's input normaliser stops updating (use it when fine-tuning a pre-trained policy: moving statistics change what the network computes)
    critic_warmup_iters: int = 0  # first K updates: only the (separate) critic learns, so a pre-trained actor is not wrecked by a random critic
    curriculum: bool = True       # raise env.level by 0.2 when 70 % of recent episodes last the full time
    start_level: float = 0.0


class Rollout:
    def __init__(self, T: int, n: int, obs: dict, act_dim: int, hidden_size: int, device):
        self.T, self.n = T, n
        self.obs = {}
        for k, v in obs.items():
            if k == "image":      # stored as bytes: 4x less memory
                self.obs[k] = torch.zeros(T, *v.shape, dtype=torch.uint8, device=device)
            else:
                self.obs[k] = torch.zeros(T, *v.shape, device=device)
        z = lambda *s: torch.zeros(T, n, *s, device=device)
        self.act, self.logp, self.rew, self.val, self.done = z(act_dim), z(), z(), z(), z()
        self.mean = z(act_dim)
        self.hidden0 = torch.zeros(1, n, max(hidden_size, 1), device=device)

    def put_obs(self, t: int, obs: dict):
        for k, v in obs.items():
            self.obs[k][t] = (v * 255).round().to(torch.uint8) if k == "image" else v

    def get_obs(self, idx=None) -> dict:
        out = {}
        for k, v in self.obs.items():
            x = v if idx is None else v[:, idx]
            out[k] = x.float() / 255.0 if k == "image" else x
        return out


class RewardScaler:
    """Divides rewards by the running std of the discounted return (as gym's NormalizeReward / VecNormalize do).
    Value targets then stay about unit size whatever the reward weights are, so the critic's loss does not swamp the policy's."""

    def __init__(self, n: int, gamma: float, device):
        self.gamma, self.G = gamma, torch.zeros(n, device=device)
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def __call__(self, rew: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        self.G = self.G * self.gamma * (1.0 - done) + rew
        n, bm, bv = self.G.numel(), self.G.mean().item(), self.G.var(unbiased=False).item()
        tot, delta = self.count + n, bm - self.mean
        self.var = (self.var * self.count + bv * n + delta ** 2 * self.count * n / tot) / tot
        self.mean += delta * n / tot
        self.count = tot
        return rew / (self.var + 1e-8) ** 0.5


def _get_obs(out: dict, use_critic: bool) -> dict:
    d = dict(as_obs(out["policy"]))
    if use_critic:
        if "critic" not in out:
            raise ValueError("this model has a privileged critic but the environment gives no 'critic' observation")
        d["critic"] = out["critic"]
    return d


def train(env, model: ActorCritic, cfg: PPOCfg, iterations: int, log_dir: str, save_every: int = 50, log=print):
    """Train `model` on `env`. Returns the list of logged rows. Checkpoints go to log_dir/model_*.pt."""
    os.makedirs(log_dir, exist_ok=True)
    base = getattr(env, "unwrapped", env)
    n, device = base.num_envs, base.device
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    lr = cfg.lr
    if cfg.curriculum:
        base.level = cfg.start_level
    out = env.reset()
    obs = _get_obs(out[0] if isinstance(out, tuple) else out, model.separate_critic)
    scaler = RewardScaler(n, cfg.gamma, device) if cfg.normalize_rewards else None
    critic_ids = {id(q) for k, q in model.named_parameters() if k.startswith("critic")}
    actor_params = [q for q in model.parameters() if id(q) not in critic_ids]
    critic_params = [q for q in model.parameters() if id(q) in critic_ids]
    buf = Rollout(cfg.rollout, n, obs, model.act_dim, model.hidden_size, device)
    hidden = model.initial_hidden(n, device)
    done = torch.ones(n, device=device)
    ep_ret, ep_len = torch.zeros(n, device=device), torch.zeros(n, device=device)
    recent = {"ret": [], "len": [], "full": []}
    rows, t0, frames = [], time.time(), 0
    f = open(os.path.join(log_dir, "progress.csv"), "w", newline="")
    writer = None

    for it in range(1, iterations + 1):
        # ---------------------------------------------------------------- collect
        buf.hidden0 = hidden.clone()
        old_sigma = model.log_std.clamp(-3.0, 0.5).exp().detach().clone()      # the exploration noise used in this whole rollout
        with torch.no_grad():
            for t in range(cfg.rollout):
                if not cfg.freeze_norm:
                    model.norm.update(obs["state"])
                if model.separate_critic:
                    model.critic_norm.update(obs["critic"])
                mean, val, hidden = model(obs, hidden, done)
                dist = model.dist(mean)
                act = dist.sample()
                buf.put_obs(t, obs)
                buf.act[t], buf.mean[t], buf.logp[t], buf.val[t], buf.done[t] = act, mean, dist.log_prob(act).sum(-1), val, done
                o, raw, term, trunc, _ = env.step(act.clamp(-1.0, 1.0))
                obs = _get_obs(o, model.separate_critic)
                done = (term | trunc).float()
                rew = scaler(raw, done) if scaler else raw
                rew = rew + cfg.gamma * val * trunc.float() * (~term).float()     # time-outs are not failures: bootstrap
                buf.rew[t] = rew
                ep_ret += raw                                                      # the log shows the unscaled reward
                ep_len += 1
                ended = done.bool()
                if ended.any():
                    recent["ret"] += ep_ret[ended].tolist()
                    recent["len"] += ep_len[ended].tolist()
                    recent["full"] += (trunc & ~term)[ended].float().tolist()
                    ep_ret[ended] = 0.0
                    ep_len[ended] = 0.0
            _, last_val, _ = model(obs, hidden, done)
        frames += cfg.rollout * n
        # ---------------------------------------------------------------- advantages (GAE)
        adv = torch.zeros_like(buf.rew)
        gae = torch.zeros(n, device=device)
        for t in reversed(range(cfg.rollout)):
            nxt_val = last_val if t == cfg.rollout - 1 else buf.val[t + 1]
            nxt_done = done if t == cfg.rollout - 1 else buf.done[t + 1]
            delta = buf.rew[t] + cfg.gamma * nxt_val * (1 - nxt_done) - buf.val[t]
            gae = delta + cfg.gamma * cfg.lam * (1 - nxt_done) * gae
            adv[t] = gae
        ret = adv + buf.val
        # ---------------------------------------------------------------- update
        kl_mean, n_kl = 0.0, 0
        warm = it <= cfg.critic_warmup_iters and model.separate_critic
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=device)
            for idx in perm.chunk(cfg.minibatches):
                mean, val = model.forward_sequence(buf.get_obs(idx), buf.hidden0[:, idx], buf.done[:, idx])
                dist = model.dist(mean)
                logp = dist.log_prob(buf.act[:, idx]).sum(-1)
                with torch.no_grad():       # exact KL(old || new) between the two Gaussians, then the Rudin et al. learning-rate rule
                    sigma = model.log_std.clamp(-3.0, 0.5).exp()
                    kl = (torch.log(sigma / old_sigma) + (old_sigma.square() + (buf.mean[:, idx] - mean).square()) / (2.0 * sigma.square())
                          - 0.5).sum(-1).mean().item()
                    if not warm:        # while only the critic learns the policy does not move, so KL says nothing about the step size
                        if kl > cfg.target_kl * 2.0:
                            lr = max(lr / 1.5, cfg.lr_min)
                        elif 0.0 < kl < cfg.target_kl / 2.0:
                            lr = min(lr * 1.5, cfg.lr_max)
                        for g in opt.param_groups:
                            g["lr"] = lr
                    kl_mean += kl
                    n_kl += 1
                a = adv[:, idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - buf.logp[:, idx]).exp()
                loss_pi = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                loss_v = (val - ret[:, idx]).square().mean()
                loss = cfg.value_coef * loss_v if warm else loss_pi + cfg.value_coef * loss_v - cfg.entropy * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                if critic_params:           # separate networks: clip each on its own so a big value loss cannot shrink the policy's step
                    torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
        kl = kl_mean / max(n_kl, 1)
        # ---------------------------------------------------------------- curriculum + log
        for k in recent:
            recent[k] = recent[k][-400:]
        full = sum(recent["full"]) / max(len(recent["full"]), 1)
        if cfg.curriculum and len(recent["full"]) >= 100 and full >= 0.7 and base.level < 1.0:
            base.level = min(1.0, base.level + 0.2)
            recent = {"ret": [], "len": [], "full": []}
            log(f"   level up -> {base.level:.1f}")
        row = {"iter": it, "frames": frames, "return": sum(recent["ret"]) / max(len(recent["ret"]), 1),
               "ep_len": sum(recent["len"]) / max(len(recent["len"]), 1), "full_episodes": full, "level": float(base.level),
               "kl": kl, "lr": lr, "std": model.log_std.exp().mean().item(), "fps": frames / (time.time() - t0)}
        rows.append(row)
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        if it % 5 == 0 or it == 1 or it == iterations:
            log(f"it {it:4d} | frames {frames:9d} | return {row['return']:8.2f} | ep len {row['ep_len']:6.1f} | "
                f"full {full:4.0%} | level {row['level']:.1f} | kl {kl:.3f} | std {row['std']:.2f} | {row['fps']:.0f} fps")
        if it % save_every == 0 or it == iterations:
            save_checkpoint(os.path.join(log_dir, "model_latest.pt"), model, {"iter": it, "ppo": asdict(cfg), "level": float(base.level)})
    f.close()
    return rows


class PolicyRunner:
    """Wraps a trained model for evaluation: keeps the memory of the recurrent models between steps."""

    def __init__(self, model: ActorCritic, num_envs: int, device):
        self.model, self.hidden = model.to(device).eval(), model.initial_hidden(num_envs, device)
        self.done = torch.ones(num_envs, device=device)

    @torch.no_grad()
    def __call__(self, policy_obs, done: torch.Tensor | None = None) -> torch.Tensor:
        if done is not None:
            self.done = done.float()
        mean, _, self.hidden = self.model(as_obs(policy_obs), self.hidden, self.done)
        self.done = torch.zeros_like(self.done)
        return mean
