"""The policy types to compare. All of them plug into the same trainer (ppo.py), the same behaviour-cloning
script and the same evaluation, so a comparison only changes `--model`.

    mlp        state only (no camera). On the camera tasks it is the "blind" baseline: sonar + goal vector.
    mlp_gru    state only, with memory (helps with the coarse wheel sensors and the unknown motor delay)
    cnn        camera + state, feed-forward
    cnn_gru    camera + state, with memory (helps when the target leaves the picture)
    cnn_tiny   camera + state, about 11 thousand weights in the part that is deployed: small enough for the ESP32-CAM itself

Observations are {"state": (N, S)} for balance and {"image": (N, H, W, C), "state": (N, S)} for the camera tasks.
When the simulator also gives a privileged {"critic": (N, K)} (true state and the hidden randomisation), the model builds a
SEPARATE critic network on it (an 'asymmetric actor-critic', Pinto et al. 2017). Only the actor is ever deployed.
Without it the critic is a head on the actor's trunk, as before.
"""
from __future__ import annotations

import torch
import torch.nn as nn

MODELS = ("mlp", "mlp_gru", "cnn", "cnn_gru", "cnn_tiny")


class RunningNorm(nn.Module):
    """Running mean and standard deviation of the state vector (saved with the policy)."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1])
        n = x.shape[0]
        mean, var = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = mean - self.mean
        self.var.copy_((self.var * self.count + var * n + delta ** 2 * self.count * n / tot) / tot)
        self.mean.copy_(self.mean + delta * n / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-6)).clamp(-8.0, 8.0)


def mlp(sizes, act=nn.ELU, last_act=True):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


class ImageEncoder(nn.Module):
    def __init__(self, shape, tiny: bool = False, out_dim: int = 128):
        super().__init__()
        h, w, c = shape
        if tiny:      # depthwise-separable, 8-bit friendly: meant for TFLite-Micro on the ESP32-CAM
            self.net = nn.Sequential(
                nn.Conv2d(c, 8, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(8, 8, 3, stride=2, padding=1, groups=8), nn.Conv2d(8, 16, 1), nn.ReLU(),
                nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16), nn.Conv2d(16, 24, 1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten())
        else:
            self.net = nn.Sequential(
                nn.Conv2d(c, 32, 5, stride=2, padding=2), nn.ELU(),
                nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.ELU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
                nn.Flatten())
        with torch.no_grad():
            n = self.net(torch.zeros(1, c, h, w)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, out_dim), nn.ELU())
        self.out_dim = out_dim

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img: (B, H, W, C) in [0, 1]."""
        x = img.permute(0, 3, 1, 2) - 0.5
        return self.head(self.net(x))


class ActorCritic(nn.Module):
    def __init__(self, name: str, obs_spec: dict, act_dim: int, hidden: int = 128, init_std: float = 0.6):
        super().__init__()
        assert name in MODELS, f"unknown model '{name}', choose from {MODELS}"
        self.name, self.obs_spec, self.act_dim = name, dict(obs_spec), act_dim
        self.uses_image = name.startswith("cnn")
        self.recurrent = name.endswith("gru")
        if self.uses_image and "image" not in obs_spec:
            raise ValueError(f"model '{name}' needs a camera; this task has none. Use mlp or mlp_gru.")
        s_dim = obs_spec["state"]
        self.norm = RunningNorm(s_dim)
        tiny = name == "cnn_tiny"
        width = 32 if tiny else hidden
        self.state_net = mlp([s_dim, width, width] if not tiny else [s_dim, width])
        feat = width
        if self.uses_image:
            self.image_net = ImageEncoder(obs_spec["image"], tiny=tiny, out_dim=48 if tiny else hidden)
            feat += self.image_net.out_dim
        self.hidden_size = hidden if self.recurrent else 0
        if self.recurrent:
            self.gru = nn.GRU(feat, hidden)
            feat = hidden
        self.pi = nn.Sequential(mlp([feat, width]), nn.Linear(width, act_dim))
        self.separate_critic = "critic" in obs_spec
        if self.separate_critic:      # own normaliser and own two hidden layers on the privileged state: no gradient shared with the actor
            self.critic_norm = RunningNorm(obs_spec["critic"])
            self.critic = nn.Sequential(mlp([obs_spec["critic"], hidden, hidden]), nn.Linear(hidden, 1))
        else:
            self.v = nn.Sequential(mlp([feat, width]), nn.Linear(width, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(torch.tensor(init_std).log())))
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)
        nn.init.zeros_(self.pi[-1].bias)

    def initial_hidden(self, n: int, device) -> torch.Tensor:
        return torch.zeros(1, n, max(self.hidden_size, 1), device=device)

    def features(self, obs: dict) -> torch.Tensor:
        f = self.state_net(self.norm(obs["state"]))
        if self.uses_image:
            f = torch.cat([f, self.image_net(obs["image"])], dim=-1)
        return f

    def value(self, obs: dict, f: torch.Tensor) -> torch.Tensor:
        """(B,) state value. With a separate critic and no privileged observation (evaluation) the value is not needed: zeros."""
        if self.separate_critic:
            if "critic" not in obs:
                return torch.zeros(f.shape[0], device=f.device)
            return self.critic(self.critic_norm(obs["critic"])).squeeze(-1)
        return self.v(f).squeeze(-1)

    def forward(self, obs: dict, hidden: torch.Tensor, done: torch.Tensor | None = None):
        """One step for a batch (B, ...). `done` (B,) zeroes the memory of environments that just restarted.
        Returns (mean, value, new_hidden)."""
        f = self.features(obs)
        if self.recurrent:
            if done is not None:
                hidden = hidden * (1.0 - done.float()).view(1, -1, 1)
            f, hidden = self.gru(f.unsqueeze(0), hidden)
            f = f.squeeze(0)
        return torch.tanh(self.pi(f)), self.value(obs, f), hidden

    def forward_sequence(self, obs: dict, hidden0: torch.Tensor, done: torch.Tensor):
        """A whole rollout (T, B, ...) for training the recurrent models."""
        T, B = done.shape
        flat = {k: v.reshape(T * B, *v.shape[2:]) for k, v in obs.items()}
        f = self.features(flat).reshape(T, B, -1)
        if self.recurrent:
            out, h = [], hidden0
            for t in range(T):
                h = h * (1.0 - done[t].float()).view(1, -1, 1)
                o, h = self.gru(f[t:t + 1], h)
                out.append(o)
            f = torch.cat(out, dim=0)
        return torch.tanh(self.pi(f)), self.value(flat, f.reshape(T * B, -1)).reshape(T, B)

    def dist(self, mean: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(mean, self.log_std.clamp(-3.0, 0.5).exp().expand_as(mean))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def obs_spec_of(env, privileged: bool = True) -> tuple[dict, int]:
    """Read the observation layout and the action size from an environment (Isaac Lab, lite or MuJoCo).
    privileged=False ignores the critic observation (the critic then shares the actor's trunk)."""
    e = getattr(env, "unwrapped", env)
    if hasattr(e, "image_shape"):
        return {"image": tuple(e.image_shape), "state": int(e.state_dim)}, int(e.act_dim)
    spec = {"state": int(e.obs_dim)}
    if privileged and getattr(e, "critic_dim", 0):
        spec["critic"] = int(e.critic_dim)
    return spec, int(e.act_dim)


def as_obs(policy_obs) -> dict:
    """Environments give {"policy": tensor} for balance and {"policy": {"image", "state"}} for the camera tasks."""
    return policy_obs if isinstance(policy_obs, dict) else {"state": policy_obs}


def save_checkpoint(path: str, model: ActorCritic, extra: dict | None = None):
    torch.save({"name": model.name, "obs_spec": model.obs_spec, "act_dim": model.act_dim, "state_dict": model.state_dict(),
                **(extra or {})}, path)


def load_checkpoint(path: str, device="cpu") -> tuple[ActorCritic, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ActorCritic(ck["name"], ck["obs_spec"], ck["act_dim"], init_std=ck.get("init_std", 0.6)).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


class _Deploy(nn.Module):
    """A feed-forward state policy with its normaliser baked in: observation in, action out."""

    def __init__(self, m: ActorCritic):
        super().__init__()
        self.norm, self.state_net, self.pi = m.norm, m.state_net, m.pi

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.pi(self.state_net(self.norm(state))))


def export_torchscript(model: ActorCritic, path: str):
    """Export an `mlp` policy as TorchScript: used as the low-level layer of the camera tasks, and the starting
    point for a C header for the ESP32 (ai/export_esp32.py does that for the MuJoCo policies)."""
    if model.name != "mlp":
        raise ValueError("only the 'mlp' model can be exported as a low-level policy")
    m = _Deploy(model).cpu().eval()
    torch.jit.trace(m, torch.zeros(1, model.obs_spec["state"])).save(path)
