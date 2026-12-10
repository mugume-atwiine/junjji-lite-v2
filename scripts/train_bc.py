"""Train any model by imitation (behaviour cloning) on recorded demonstrations. No simulator needed.

    python scripts/train_bc.py --demos demos/mixed_lite --model cnn --epochs 30
    python scripts/train_bc.py --demos demos/mixed_isaac --model cnn_gru --epochs 30

The checkpoint has the same format as train.py's, so eval.py scores it, and train.py --resume continues it
with reinforcement learning (imitation first, then RL, is usually the fastest route for the camera tasks).
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from junji_lite2.models import ActorCritic, save_checkpoint  # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--demos", required=True)
p.add_argument("--model", default="cnn")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seq", type=int, default=25, help="recurrent models: steps per training sequence")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--run", default=None)
args = p.parse_args()

files = sorted(glob.glob(os.path.join(args.demos, "shard_*.npz")))
if not files:
    raise SystemExit(f"no shard_*.npz in {args.demos}")
shards = [np.load(f) for f in files]
img = np.concatenate([s["image"] for s in shards])        # (T, N, H, W, C)
state = np.concatenate([s["state"] for s in shards])
action = np.concatenate([s["action"] for s in shards])
done = np.concatenate([s["done"] for s in shards])
T, N = done.shape
dev = args.device
model = ActorCritic(args.model, {"image": tuple(img.shape[2:]), "state": state.shape[-1]}, action.shape[-1]).to(dev)
model.norm.update(torch.from_numpy(state).to(dev))
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
print(f"{T * N:,} frames from {len(files)} files | model {model.name} ({model.num_parameters():,} weights) on {dev}")
to = lambda a, sl: torch.from_numpy(a[sl]).to(dev)

for epoch in range(1, args.epochs + 1):
    tot, cnt = 0.0, 0
    if model.recurrent:      # whole sequences, a few robots at a time
        starts = [(t, n0) for t in range(0, T - args.seq + 1, args.seq) for n0 in range(0, N, 8)]
        np.random.shuffle(starts)
        for t, n0 in starts:
            sl = (slice(t, t + args.seq), slice(n0, n0 + 8))
            obs = {"image": to(img, sl).float() / 255.0, "state": to(state, sl)}
            d = to(done, sl).float()
            d[0] = 1.0
            mean, _ = model.forward_sequence(obs, model.initial_hidden(d.shape[1], dev), d)
            loss = (mean - to(action, sl)).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, cnt = tot + loss.item(), cnt + 1
    else:                    # single frames, shuffled
        idx = np.random.permutation(T * N)
        fi, fs, fa = img.reshape(T * N, *img.shape[2:]), state.reshape(T * N, -1), action.reshape(T * N, -1)
        for k in range(0, len(idx), 256):
            j = np.sort(idx[k:k + 256])
            obs = {"image": torch.from_numpy(fi[j]).to(dev).float() / 255.0, "state": torch.from_numpy(fs[j]).to(dev)}
            mean, _, _ = model(obs, model.initial_hidden(len(j), dev))
            loss = (mean - torch.from_numpy(fa[j]).to(dev)).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, cnt = tot + loss.item(), cnt + 1
    print(f"epoch {epoch:3d} | imitation loss {tot / max(cnt, 1):.4f}")

run = args.run or f"bc_{os.path.basename(os.path.normpath(args.demos))}_{model.name}"
out = os.path.join(ROOT, "runs", run)
os.makedirs(out, exist_ok=True)
save_checkpoint(os.path.join(out, "model_latest.pt"), model, {"bc_demos": args.demos, "level": 1.0})
print("saved", os.path.join(out, "model_latest.pt"))
