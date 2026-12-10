"""Put a vision-language-action (VLA) model in the driver's seat and score it like every other policy.

The VLA gets what the real robot would send it: the camera picture, a sentence ("follow the black line on the
floor") and the 13-number state. It answers with a speed and a turn command. The balance layer underneath stays
the same, so a slow model cannot make Junji fall over: it can only drive badly.

    # 1. start a model server (the example serves one of our own checkpoints; swap in your VLA)
    python scripts/vla_server_example.py --checkpoint runs/bc_mixed_lite_cnn/model_latest.pt --port 8000
    # 2. evaluate it
    python scripts/eval_vla.py --backend lite --task mixed --num_envs 8 --vla http://127.0.0.1:8000/act --hold 3
    python scripts/eval_vla.py --task mixed --num_envs 16 --image 120 160 --vla http://gpu-box:8000/act --hold 5

--hold k: the model decides every k-th camera step and its command is held in between (10 Hz / k). Set it to what
your model really manages: a VLA that needs 0.5 s per answer is --hold 5.

Wire protocol (one HTTP POST per robot per decision):
    request  {"instruction": str, "image_png_b64": str (RGB), "state": [13 floats], "task": str}
    reply    {"action": [speed, turn]}   each in [-1, 1]  (x 0.30 m/s, x 1.5 rad/s)
"""
import base64
import io
import json
import os
import urllib.request

from common import ROOT, add_isaac_args, base_parser, launch, make_env

parser = base_parser(__doc__)
parser.set_defaults(task="mixed")
parser.add_argument("--vla", required=True, help="URL of the model server's act endpoint")
parser.add_argument("--hold", type=int, default=3, help="camera steps between model decisions")
parser.add_argument("--episodes", type=int, default=40)
parser.add_argument("--level", type=float, default=1.0)
parser.add_argument("--name", default=None, help="label for the table")
parser.add_argument("--timeout", type=float, default=30.0)
add_isaac_args(parser)
args = parser.parse_args()
if args.task == "balance":
    raise SystemExit("VLA evaluation is for the camera tasks")
if args.num_envs is None:
    args.num_envs = 8
app = launch(args)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from junji_lite2.core.tasks import INSTRUCTIONS, TASKS  # noqa: E402
from junji_lite2.evaluate import evaluate, write_table  # noqa: E402

env = make_env(args)
base = getattr(env, "unwrapped", env)
n, dev = base.num_envs, base.device
base.level = args.level
tasks = [TASKS[i] for i in base.world.task_id.tolist()]
held = torch.zeros(n, 2, device=dev)
count = 0


def ask(image: np.ndarray, state, task: str):
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    png = io.BytesIO()
    Image.fromarray(image).save(png, format="PNG")
    body = json.dumps({"instruction": INSTRUCTIONS[task], "image_png_b64": base64.b64encode(png.getvalue()).decode(),
                       "state": [round(float(x), 5) for x in state], "task": task}).encode()
    req = urllib.request.Request(args.vla, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        return json.loads(r.read())["action"]


def vla(obs, done):
    global held, count
    if count % args.hold == 0:
        imgs = (obs["image"] * 255).round().to(torch.uint8).cpu().numpy()
        states = obs["state"].cpu().numpy()
        held = torch.tensor([ask(imgs[i], states[i], tasks[i]) for i in range(n)], dtype=torch.float32, device=dev).clamp(-1, 1)
    count += 1
    return held


label = args.name or f"VLA {args.vla} @ {10 / args.hold:.1f} Hz"
row = evaluate(env, vla, args.episodes, label, 0, args.seed)
print(row)
out = os.path.join(ROOT, "results", f"vla_{args.task}_{args.backend}")
write_table([row], out, f"Junji Lite v2: VLA on {args.task} ({args.backend})",
            f"{n} environments, level {args.level}, model decides at {10 / args.hold:.1f} Hz. ms_per_step includes the network round trip.")
print("wrote", out + ".md")
env.close()
if app is not None:
    app.close()
