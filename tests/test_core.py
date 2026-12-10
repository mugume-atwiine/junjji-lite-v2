"""Checks that need no Isaac and no GPU: run them after any change to junji_lite2/core, models.py or ppo.py.

    python tests/test_core.py          (or: pytest tests)
"""
import math
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from junji_lite2.core.encoder import SlotEncoder  # noqa: E402
from junji_lite2.core.lite_sim import LiteBalanceEnv, LiteVisionEnv  # noqa: E402
from junji_lite2.core.logic import BalanceCfg, VisionCfg, quat_from_yaw_pitch, yaw_pitch_from_quat  # noqa: E402
from junji_lite2.core.motor import TTMotor, dead_band_compensation  # noqa: E402
from junji_lite2.core.params import load_params  # noqa: E402
from junji_lite2.core.tasks import TASKS, TaskCfg  # noqa: E402
from junji_lite2.models import MODELS, ActorCritic, load_checkpoint, obs_spec_of  # noqa: E402
from junji_lite2.ppo import PPOCfg, PolicyRunner, train  # noqa: E402

P = load_params()


def test_params_match_the_cad():
    assert abs(P.wheel_radius - 0.0325) < 1e-6 and 0.14 < P.track < 0.16
    assert 0.4 < P.body_mass + 2 * P.wheel_mass < 0.7
    assert 0.15 < P.cam_height < 0.20 and 50 < math.degrees(P.cam_hfov) < 58


def test_motor_dead_band_and_stall():
    m = TTMotor(P, 1, "cpu", randomize=False, max_delay_steps=0)
    m.reset(torch.tensor([0]))
    still = torch.zeros(1, 2)
    m.command(torch.full((1, 2), 0.10))
    assert m.torque(still).abs().max() < 1e-6, "10 % duty is inside the dead band: the wheel must not move"
    m.command(torch.full((1, 2), 1.0))
    t = m.torque(still)[0, 0].item()
    assert 0.09 < t < 0.13, t                                   # stall torque minus gearbox friction
    assert m.torque(torch.full((1, 2), P.no_load_speed)).abs().max() < 0.03   # no torque left at no-load speed
    assert dead_band_compensation(torch.tensor([0.5]), 0.18).item() > 0.5


def test_encoder_counts_edges():
    e = SlotEncoder(P.encoder_edges_per_rev, 1, "cpu")
    e.reset(torch.tensor([0]), torch.zeros(1, 2))
    w = 6.0                                                     # rad/s, about 0.2 m/s
    for k in range(1, 60):
        est = e.update(torch.full((1, 2), w * 0.01 * k), torch.full((1, 2), 0.5))
    assert abs(est[0, 0].item() - w) < 2 * (2 * math.pi / 40) / 0.05, est      # within two counts per window


def test_quaternion_round_trip():
    yaw, pitch = torch.tensor([0.7, -2.0]), torch.tensor([0.2, -0.1])
    p2, y2 = yaw_pitch_from_quat(quat_from_yaw_pitch(yaw, pitch))
    assert torch.allclose(p2, pitch, atol=1e-5) and torch.allclose(y2, yaw, atol=1e-5)


def test_expert_solves_every_task_on_the_pid_balance_layer():
    torch.manual_seed(0)
    env = LiteVisionEnv(32, "cpu", VisionCfg(task=TaskCfg(task="mixed")))
    obs, _ = env.reset()
    assert obs["policy"]["image"].shape == (32, 60, 80, 3) and obs["policy"]["state"].shape == (32, 13)
    falls, best = 0, {k: torch.zeros(32) for k in ("goals_reached", "line_metres")}
    follow_err = []
    for _ in range(250):
        s = env.phys.state()
        obs, rew, term, trunc, ex = env.step(env.world.expert(s.pos, s.yaw))
        falls += int(ex["events"]["fallen"].sum())
        for k in best:
            best[k] = torch.maximum(best[k], ex["metrics"][k])
        follow_err.append(ex["metrics"]["follow_error_m"][env.world.is_task("follow")].mean().item())
    assert falls == 0, f"{falls} falls: the balance layer is not holding"
    for task in ("avoid", "goto"):
        assert best["goals_reached"][env.world.is_task(task)].mean() >= 2.0, task
    assert best["line_metres"][env.world.is_task("line")].mean() > 3.0
    assert sum(follow_err[100:]) / 150 < 0.2
    assert 0.02 <= obs["policy"]["state"][:, 4].min() and obs["policy"]["image"].max() <= 1.0


def test_every_model_runs_and_trains_one_update():
    with tempfile.TemporaryDirectory() as d:
        bal = LiteBalanceEnv(16, "cpu", BalanceCfg())
        vis = LiteVisionEnv(8, "cpu", VisionCfg(task=TaskCfg(task="mixed")))
        for name in MODELS:
            env = vis if name.startswith("cnn") else bal
            spec, act = obs_spec_of(env)
            model = ActorCritic(name, spec, act)
            rows = train(env, model, PPOCfg(rollout=4, epochs=1, minibatches=2), 2, os.path.join(d, name), log=lambda *_: None)
            assert len(rows) == 2 and math.isfinite(rows[-1]["kl"])
            again, _ = load_checkpoint(os.path.join(d, name, "model_latest.pt"))
            out = env.reset()[0]["policy"]
            a = PolicyRunner(again, env.num_envs, "cpu")(out)
            assert a.shape == (env.num_envs, 2) and a.abs().max() <= 1.0
        assert ActorCritic("cnn_tiny", obs_spec_of(vis)[0], 2).num_parameters() < 15_000     # small enough for an ESP32-CAM
        assert len(TASKS) == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
    print("all passed")
