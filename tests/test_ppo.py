"""Tests for the reward config, the privileged critic and the PPO trainer pieces (CPU, about 30 s):   python tests/test_ppo.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from junji_lite2.core.lite_sim import LiteBalanceEnv  # noqa: E402
from junji_lite2.core.logic import FALL_PITCH, BalanceCfg, RewardCfg, RobotState  # noqa: E402
from junji_lite2.models import ActorCritic, obs_spec_of  # noqa: E402
from junji_lite2.ppo import PPOCfg, RewardScaler, train  # noqa: E402


def test_legacy_reward_is_the_original_formula():
    """RewardCfg() must reproduce the project's first reward exactly, so old results stay comparable."""
    env = LiteBalanceEnv(16, cfg=BalanceCfg(reward=RewardCfg()))
    env.reset()
    env.step(torch.rand(16, 2) * 2 - 1)
    lg = env.logic
    s = env.phys.state()
    rew, fallen, _ = lg.reward_done(s)
    v_err, y_err = s.v_fwd - lg.v_cmd, s.yaw_rate - lg.yaw_cmd
    old = (0.2 + 1.0 * torch.exp(-(v_err / 0.15) ** 2) + 0.5 * torch.exp(-(y_err / 0.6) ** 2) - 1.0 * s.pitch ** 2 - 0.02 * s.pitch_rate ** 2
           - 0.05 * (lg.action - lg.prev_action).square().sum(1) - 0.01 * lg.action.square().sum(1))
    old = torch.where(fallen, torch.full_like(old, -20.0), old)
    assert torch.allclose(rew, old, atol=1e-6)


def test_v2_reward_gives_a_slope_where_legacy_is_flat():
    """At a 0.3 m/s speed error the narrow legacy kernel is ~0 with no slope; v2 still pays something and pays more when closer."""
    def tracking(r, err):
        e = torch.tensor(err)
        return (r.v_w * torch.exp(-(e / r.v_sigma) ** 2) + r.v_w2 * torch.exp(-(e / r.v_sigma2) ** 2)).item()
    leg, v2 = RewardCfg(), RewardCfg.v2()
    assert tracking(leg, 0.30) < 0.02
    assert tracking(v2, 0.30) > tracking(leg, 0.30) + 0.2
    assert tracking(v2, 0.15) > tracking(v2, 0.30) > tracking(v2, 0.45)       # monotone: closer is always better
    assert tracking(v2, 0.0) > tracking(leg, 0.0) * 0.9                       # still worth about as much at zero error


def test_fall_gives_the_fall_penalty():
    env = LiteBalanceEnv(4, cfg=BalanceCfg(reward=RewardCfg.v2()))
    env.reset()
    z = torch.zeros(4)
    s = RobotState(pitch=torch.full((4,), FALL_PITCH + 0.1), pitch_rate=z, yaw=z, yaw_rate=z, wheel_pos=torch.zeros(4, 2),
                   wheel_vel=torch.zeros(4, 2), pos=torch.zeros(4, 2), v_fwd=z)
    rew, fallen, _ = env.logic.reward_done(s)
    assert fallen.all() and torch.allclose(rew, torch.full((4,), RewardCfg.v2().fall))


def test_privileged_observation():
    env = LiteBalanceEnv(8)
    o = env.reset()[0]
    assert o["policy"].shape == (8, 9) and o["critic"].shape == (8, env.critic_dim)
    o2 = env.step(torch.zeros(8, 2))[0]
    assert torch.isfinite(o2["critic"]).all() and o2["critic"].abs().max() < 50.0       # roughly unit-scaled
    assert "critic" in obs_spec_of(env)[0] and "critic" not in obs_spec_of(env, privileged=False)[0]


def test_critic_is_separate_and_actor_never_sees_privileged_inputs():
    env = LiteBalanceEnv(8)
    spec, a = obs_spec_of(env)
    m = ActorCritic("mlp", spec, a)
    o = env.reset()[0]
    obs = {"state": o["policy"], "critic": o["critic"]}
    mean0, v0, _ = m(obs, m.initial_hidden(8, "cpu"))
    obs2 = {"state": o["policy"], "critic": o["critic"] + 5.0}          # change only the privileged input
    mean1, v1, _ = m(obs2, m.initial_hidden(8, "cpu"))
    assert torch.equal(mean0, mean1), "the policy must not depend on the privileged observation"
    assert not torch.equal(v0, v1), "the value must depend on it"
    critic_ids = {id(p) for p in m.critic.parameters()} | {id(p) for p in m.critic_norm.parameters()}
    deploy_params = list(m.state_net.parameters()) + list(m.pi.parameters()) + list(m.norm.parameters())
    assert not any(id(p) in critic_ids for p in deploy_params)
    # evaluation gives no privileged input: still works (the value is a dummy)
    mean2, v2, _ = m({"state": o["policy"]}, m.initial_hidden(8, "cpu"))
    assert torch.equal(mean0, mean2) and (v2 == 0).all()


def test_recurrent_model_with_privileged_critic_trains():
    env = LiteBalanceEnv(16)
    spec, a = obs_spec_of(env)
    m = ActorCritic("mlp_gru", spec, a)
    cfg = PPOCfg(rollout=8, epochs=1, minibatches=2)
    rows = train(env, m, cfg, 2, "/tmp/_test_ppo_gru", save_every=1000, log=lambda *_: None)
    assert len(rows) == 2 and all(r["kl"] == r["kl"] for r in rows)         # no NaN


def test_reward_scaler_is_scale_invariant():
    """The same reward stream times 0.1, 1 or 100 must give (almost) the same normalised rewards, so reward weights do not matter to the critic."""
    outs = []
    for scale in (0.1, 1.0, 100.0):
        torch.manual_seed(0)
        sc = RewardScaler(64, 0.99, "cpu")
        out = None
        for _ in range(600):
            r = (torch.randn(64) * 0.3 + 1.0) * scale
            out = sc(r, (torch.rand(64) < 0.01).float())
        outs.append(out.abs().mean().item())
    assert max(outs) / min(outs) < 1.2, outs


def test_kl_learning_rate_rule_moves_the_right_way():
    """Same trainer, two target KLs: a tiny target forces the learning rate down, a huge one lets it rise."""
    def final_lr(target):
        torch.manual_seed(0)
        env = LiteBalanceEnv(16)
        m = ActorCritic("mlp", *obs_spec_of(env))
        rows = train(env, m, PPOCfg(rollout=8, epochs=2, minibatches=2, lr=1e-3, target_kl=target), 12, "/tmp/_test_ppo_kl", save_every=1000, log=lambda *_: None)
        return rows[-1]["lr"]
    assert final_lr(1e-6) < 1e-3 < final_lr(10.0)


def test_critic_warmup_leaves_the_actor_untouched():
    """During the warm-up updates only the critic learns: the actor weights, the exploration noise and the learning rate must not move."""
    torch.manual_seed(0)
    env = LiteBalanceEnv(16)
    m = ActorCritic("mlp", *obs_spec_of(env))
    before = {k: v.clone() for k, v in m.state_dict().items() if k.startswith(("state_net", "pi", "log_std"))}
    critic_before = {k: v.clone() for k, v in m.state_dict().items() if k.startswith("critic.")}
    rows = train(env, m, PPOCfg(rollout=8, epochs=2, minibatches=2, critic_warmup_iters=3), 3, "/tmp/_test_ppo_warm", save_every=1000, log=lambda *_: None)
    after = m.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before), "actor changed during warm-up"
    assert any(not torch.equal(critic_before[k], after[k]) for k in critic_before), "critic did not learn"
    assert all(r["lr"] == 1e-3 for r in rows)


def test_freeze_norm_keeps_the_actor_input_statistics():
    torch.manual_seed(0)
    env = LiteBalanceEnv(16)
    m = ActorCritic("mlp", *obs_spec_of(env))
    m.norm.update(torch.randn(500, 9) * 3.0)
    mean0, var0 = m.norm.mean.clone(), m.norm.var.clone()
    train(env, m, PPOCfg(rollout=8, epochs=1, minibatches=2, freeze_norm=True), 2, "/tmp/_test_ppo_fz", save_every=1000, log=lambda *_: None)
    assert torch.equal(mean0, m.norm.mean) and torch.equal(var0, m.norm.var)
    c0 = m.critic_norm.count.item()
    assert c0 > 1.0, "the critic's own normaliser must still learn"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all passed")
