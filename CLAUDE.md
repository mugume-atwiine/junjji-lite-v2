# Junji Lite v2: project notes for Claude Code

Small two-wheeled self-balancing robot (ESP32). Goal: train policies in simulation, test on the real robot,
use dashboard data to make the simulation closer to reality, retrain. Small progress every day.
Upstream: repo Pearl-Labs-Uganda/pearl-bot-1-Junji, branch kats-ai. README.md in this folder is the main guide.

## How we work (the owner asked for this)
- Train TOGETHER, step by step, on the owner's machine. No black-box runs. Explain each step first.
- Tie steps to the two papers: PPO (Schulman et al. 2017, arXiv 1707.06347) and
  "Learning to Walk in Minutes" (Rudin et al. 2021, arXiv 2109.11978). Say what the paper says and how we use it.
  Only quote what was actually checked; say so when something is unverified.
- Explain simply (the owner is a robotics beginner). Show results honestly, including failures.
- One project folder only (this one). Do not create copies. Keep README.md and DAY_LOG.md up to date.
- Never ask for, store or repeat access tokens.

## Setup
- Use the .venv in this folder: `pip install torch numpy pillow mujoco matplotlib jupyter ipykernel nbformat`
- Run everything from this folder (the one that contains `scripts/` and `junji_lite2/`).

## Commands
- Tests: `python tests/test_core.py`, `python tests/test_mujoco.py`, `python tests/test_ppo.py`
- Physics check: `python sim_junji_lite_v2.py test`
- Live viewer: `python scripts/view.py --policy runs/trained_mujoco_B/model_latest.pt --cmd 0.2 --camera fixed`
- Command-following check: `python scripts/check_tracking.py` (fall rate alone hides inverted or drifting policies)
- Ablation: `python scripts/ablate.py`; training: `python scripts/train.py --backend mujoco ...`
- Notebook (run cell by cell): `notebooks/train_together.ipynb`

## Where things stand (Day 3)
- Backends: lite (torch pendulum), mujoco (real URDF, CPU), isaac (never run, needs RTX GPU, parked).
- Firmware PID is the reference. Learned policies from scratch are NOT fit for the real robot:
  A drifts backward, B drives the wrong way (inverted response, 0.6% falls), C follows but falls 44%.
- Hypothesis (untested): the curriculum gives zero/tiny commands early, so the policy learns to ignore them.
- Next experiments: full-range commands from the first update; mlp_gru on PID data; command-following in the
  pass criteria; curriculum level can go down; then compare with real-robot data.
- Needed from owner: dashboard export format (file type, columns, sample rows, logging rate, can fixed commands be sent).
- Later: camera tasks (cnn, cnn_tiny for ESP32-CAM), memory tasks, richer scenes, Isaac Lab.
