"""A model server that speaks eval_vla.py's protocol. Out of the box it serves one of our own checkpoints, so
you can test the whole loop. To evaluate a real VLA, replace the body of Policy with your model.

    python scripts/vla_server_example.py --checkpoint runs/bc_mixed_lite_cnn/model_latest.pt --port 8000

Where a real VLA goes (see Policy.act):
  * image: PIL RGB image, the size the simulator sends (e.g. 160 x 120). Resize it to what the model wants (224 x 224...).
  * instruction: plain English, e.g. "drive to the red ball".
  * return [speed, turn] in [-1, 1]. A VLA trained on robot arms outputs arm poses, not wheel commands: it has to
    be fine-tuned on Junji data first. scripts/record_demos.py records that data (image, state, action, instruction).
"""
import argparse
import base64
import io
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from junji_lite2.models import load_checkpoint  # noqa: E402


class Policy:
    """Replace this class with your VLA. Keep the act() signature."""

    def __init__(self, checkpoint: str, device: str):
        self.model, _ = load_checkpoint(checkpoint, device)
        self.device = device
        if self.model.recurrent:
            raise SystemExit("this example keeps no memory between calls: serve a feed-forward model (mlp, cnn, cnn_tiny)")
        self.hw = self.model.obs_spec.get("image", (60, 80, 3))[:2]

    @torch.no_grad()
    def act(self, image: Image.Image, instruction: str, state: list) -> list:
        img = np.asarray(image.convert("RGB").resize((self.hw[1], self.hw[0]), Image.BILINEAR), dtype=np.float32) / 255.0
        obs = {"image": torch.from_numpy(img).unsqueeze(0).to(self.device), "state": torch.tensor([state], dtype=torch.float32, device=self.device)}
        mean, _, _ = self.model(obs, self.model.initial_hidden(1, self.device))
        return mean[0].tolist()


class Handler(BaseHTTPRequestHandler):
    policy: Policy = None

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        image = Image.open(io.BytesIO(base64.b64decode(req["image_png_b64"])))
        body = json.dumps({"action": self.policy.act(image, req["instruction"], req["state"])}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines on your network")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    Handler.policy = Policy(a.checkpoint, a.device)
    print(f"serving {a.checkpoint} on http://{a.host}:{a.port}/act")
    HTTPServer((a.host, a.port), Handler).serve_forever()
