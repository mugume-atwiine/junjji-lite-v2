# Junji Lite v2 for Isaac Sim / Isaac Lab

Junji Lite v2 is Lite v1 with a camera (ESP32-CAM) and wheel speed sensors. This folder is its simulation:
the robot model, five training environments, five policy types to compare, and a harness for
vision-language-action (VLA) models.

**Status (11 Nov 2026).** The robot model, the tasks, the sensor models, the trainer and all scripts were run
and tested without Isaac (MuJoCo and the built-in torch simulator; see [What was tested](#what-was-tested)).
**The Isaac Lab environments themselves have not been run yet**: they were written against the Isaac Lab 2.3.2
source, but no Isaac machine was available. Expect to fix small things on the first launch; step 2 below is that first launch.

![Junji Lite v2](../../../designs/renders/junji_lite_v2_hero.png)

| What the ESP32-CAM sees (MuJoCo check scene) | Front |
|---|---|
| ![camera view](../../../designs/renders/junji_lite_v2_camera_view.png) | ![front](../../../designs/renders/junji_lite_v2_front.png) |

## How the robot is controlled (in the simulator and on the real robot)

```
camera policy, 10 Hz      picture + 13 numbers  ->  "go this fast, turn this fast"      laptop, or the ESP32-CAM itself
balance layer, 100 Hz     IMU + wheel sensors   ->  motor duty                          ESP32 DevKit (PID sketch or a trained policy)
```

The camera policy never touches the motors. A slow or wrong model can drive badly, but it cannot make Junji fall over.
That is also why very different models (a 11 k-weight CNN, a GRU, a VLA on a GPU server) can be compared fairly: only the top layer changes.

## Files

| File | What it is |
|---|---|
| `junji_lite_v2.urdf`, `meshes/` | Robot description, generated from the CAD. Do not edit by hand. |
| `junji_lite_v2_frames.json` | Camera, IMU and sonar positions, wheel radius, track, masses, motor numbers. Generated from the CAD; every simulator reads it. |
| `sim_junji_lite_v2.py` | Check in MuJoCo (no Isaac, no GPU): balance, push, drive, turn; renders the pictures above. |
| `junji_lite2/core/` | Robot and task logic in plain torch: TT motor, slot encoder, IMU, ESP32-CAM image model, balance controller, the four camera tasks, and a small simulator (`lite_sim.py`). |
| `junji_lite2/isaac/` | The Isaac Lab environments (`balance_env.py`, `vision_env.py`) and the robot config (`robot_cfg.py`). Thin: they move data between Isaac and `core/`. |
| `junji_lite2/models.py`, `ppo.py`, `evaluate.py` | The policy types, the trainer, the scoring loop. |
| `scripts/` | `train.py`, `eval.py`, `record_demos.py`, `train_bc.py`, `eval_vla.py`, `vla_server_example.py`. |
| `junji_lite2/core/mujoco_sim.py` | The balance environment on MuJoCo physics and the real URDF (`--backend mujoco`). CPU only. |
| `notebooks/train_together.ipynb` | Step-by-step training notebook with the two papers explained next to the code: run it cell by cell. |
| `scripts/check_tracking.py` | Does a policy follow the speed command? Holds a fixed command and prints the speed reached. |\n| `scripts/ablate.py` | Train PPO / reward / critic variants from scratch and score them (section "PPO, reward and critic"). |
| `scripts/view.py` | Watch the balance task live in MuJoCo (a 3D window), or save a video. |
| `tests/test_core.py`, `tests/test_mujoco.py`, `tests/test_ppo.py` | Tests that run anywhere (`python tests/test_core.py`, `python tests/test_mujoco.py`, `python tests/test_ppo.py`). |

## The robot model

Frames follow ROS: `base_link` is the torso and both legs, origin at the middle of the wheel axle. **x forward, y left, z up.**

| | |
|---|---|
| Total mass | 523 g (body 454 g, each wheel 34 g) |
| Centre of mass | 89 mm above the axle |
| Wheels | 65 mm, track 151 mm. Joints `left_wheel_joint`, `right_wheel_joint`, positive = forward |
| Motors | TT 1:48 through a ZK-5AD, PWM capped at 9.6 V: 0.125 N·m stall, 33 rad/s no load, **18 % dead band** |
| Wheel sensors | 20-slot disc, both edges counted: 40 counts per turn (8 mm of travel per count). No direction: the sign comes from the motor command |
| Camera | 169 mm above the floor, looking 12° down. Stock OV2640 lens: 65° diagonal = 54° × 42°. Nearest floor it sees: 0.26 m ahead |
| Sonar | HC-SR04 above the camera, 15° cone, 4 m |

Masses use CAD volume × PLA at 55 % fill for printed parts and typical values for bought parts. Weigh the real parts and edit `MASS_G` in `designs/cad/junji_lite_v2/make_urdf_lite2.py`.

**What the simulator models on purpose**, because these are what break policies on the real robot:

- Motor: torque falls with speed; nothing moves below the dead band; each motor is 0.8–1.15× nominal; 0–30 ms command delay (also stands in for gearbox backlash, which is not modelled as geometry).
- Wheel sensors: coarse counts over a 50 ms window, sign taken from the command.
- IMU: a mounting bias of up to ±0.02 rad per episode, plus noise.
- Camera: 10 frames per second, 1–3 frames late, exposure and colour shifts, noise, JPEG blocks, dropped frames (`core/camera_fx.py`).
- Body: mass 0.85–1.2×, tyre grip 0.5–1.1 (Isaac), centre of mass shifted (lite simulator).

## Environments

| Id | Policy sees | Policy outputs | Rate |
|---|---|---|---|
| `Junji-Lite2-Balance-v0` | 9 numbers: lean, lean rate, turn rate, 2 wheel speeds, speed and turn command, last action | left and right motor duty | 100 Hz |
| `Junji-Lite2-Vision-Avoid-v0` | 80 × 60 colour picture + 13 numbers | speed and turn command (× 0.30 m/s, × 1.5 rad/s) | 10 Hz |
| `Junji-Lite2-Vision-Goto-v0` | same | same | 10 Hz |
| `Junji-Lite2-Vision-Line-v0` | same | same | 10 Hz |
| `Junji-Lite2-Vision-Follow-v0` | same | same | 10 Hz |
| `Junji-Lite2-Vision-Mixed-v0` | same; each environment gets one of the four tasks | same | 10 Hz |

The 13 numbers: lean, lean rate, turn rate, forward speed from the wheel sensors, sonar range, last action (2), goal direction (2, only for *avoid*), which task (4).

| Task | Arena (3 × 3 m, 0.4 m walls) | Reward | Ends when |
|---|---|---|---|
| avoid | 2–6 obstacles; the goal is given as numbers, the obstacles only show in the picture and the sonar | progress to the goal, +5 on arrival, then a new goal | collision, fall |
| goto | a red ball, 0–3 obstacles; no goal numbers | same | collision, fall |
| line | a black 25 mm line in a wobbly loop | metres along the line, minus distance off it | more than 0.35 m off the line, fall |
| follow | a blue 0.5 m cylinder walking a smooth path | staying 0.6 m behind it and facing it | collision, fall |

Episodes last 30 s (balance: 10 s). Difficulty is a `level` from 0 to 1 that the trainer raises as the policy improves: more obstacles, faster person, more randomisation, stronger shoves.

## Policy types

| `--model` | Input | Weights | Why compare it |
|---|---|---|---|
| `mlp` | numbers only | 51 k | Balance baseline. On camera tasks it is the "blind" baseline (sonar + goal direction). |
| `mlp_gru` | numbers only, with memory | 150 k | Memory can make up for coarse wheel sensors and unknown delay. |
| `cnn` | picture + numbers | 329 k | The standard camera policy. |
| `cnn_gru` | picture + numbers, with memory | 445 k | Remembers a target that left the picture. |
| `cnn_tiny` | picture + numbers | 14 k (11 k deployed) | Small enough to run on the ESP32-CAM itself. |
| a VLA | picture + a sentence + numbers | billions, on a GPU server | See [VLA models](#vla-models). |

All are trained by the same PPO (`junji_lite2/ppo.py`) or by imitation (`scripts/train_bc.py`), and scored by the same loop. PPO is the only RL algorithm included; SAC is not.

## Step by step

All commands run from this folder (`ai/isaac/junji_lite_v2`).

### 1. Check without Isaac (any computer, a few minutes)

```bash
pip install torch numpy pillow mujoco
python tests/test_core.py                                   # 6 tests
MUJOCO_GL=egl python sim_junji_lite_v2.py test              # MuJoCo: balance, push, drive, turn. Ends with PASS
python scripts/train.py --backend lite --task balance --model mlp --iters 60     # the trainer, on the built-in simulator
python scripts/eval.py  --backend lite --task mixed --policies expert zero random
```

`--backend lite` is a small torch simulator with the same tasks and observations: textbook two-wheel pendulum physics and a flat-colour ray-cast camera. Use it to check a model or a script. A policy trained there needs fine-tuning in Isaac; do not put it on the robot.

### 2. First launch in Isaac Lab

Needs Isaac Lab 2.3 on Isaac Sim 5.x and an RTX GPU. Use the Python that has `isaaclab` installed (`./isaaclab.sh -p` from the Isaac Lab folder, or the venv's `python`).

```bash
# a) does the robot load and stay up?   (balance, with the viewer)
python scripts/eval.py --task balance --num_envs 16 --policies zero --episodes 16 --gui
# b) does the camera work?              (camera tasks, 8 arenas, scripted expert drives)
python scripts/eval.py --task mixed --num_envs 8 --policies expert --episodes 8 --gui
```

What to look at on this first run, in order:

1. **The URDF imports** and 16 robots stand on the ground with wheels touching (not sunk, not floating).
2. With `zero` the robots **fall over within about a second**. If they do not fall, the wheel joints are being driven by something else.
3. In (b) the robots **balance and drive** under the expert. If they fall at once, check the wheel-joint sign and the lean sign first (`junji_lite2/isaac/common.py`, `robot_state`).
4. **The camera looks forward and slightly down** from the face (the picture should resemble the one above). If it looks at the sky or sideways, the fix is the `rot=` of the camera offset in `vision_env.py`.
5. The obstacles, red ball, blue person and black line **appear where the expert drives**. Objects a task does not use sit 5 m under the floor.

### 3. Train and compare

```bash
# balance: this becomes the 100 Hz layer on the DevKit
python scripts/train.py --task balance --model mlp     --iters 1500
python scripts/train.py --task balance --model mlp_gru --iters 1500
python scripts/eval.py  --task balance --policies zero runs/balance_mlp_isaac_s0/model_latest.pt runs/balance_mlp_gru_isaac_s0/model_latest.pt

# camera tasks: imitation first, then RL (much faster than RL from scratch)
python scripts/record_demos.py --task mixed --num_envs 64 --steps 1500 --out demos/mixed_isaac
for m in mlp cnn_tiny cnn cnn_gru; do python scripts/train_bc.py --demos demos/mixed_isaac --model $m --epochs 30; done
python scripts/train.py --task mixed --resume runs/bc_mixed_isaac_cnn/model_latest.pt --iters 2000 --run mixed_cnn
python scripts/eval.py  --task mixed --policies expert zero runs/bc_mixed_isaac_mlp/model_latest.pt \
        runs/bc_mixed_isaac_cnn_tiny/model_latest.pt runs/bc_mixed_isaac_cnn/model_latest.pt runs/mixed_cnn/model_latest.pt
```

`eval.py` writes `results/<task>_<backend>.md`: one row per policy, same arenas for all.
Defaults: 4096 environments for balance, 256 for the camera tasks (each renders a 160 × 120 frame; lower `--num_envs` if the GPU runs out of memory).

To let a trained balance policy be the low-level layer under the camera tasks, pass `--low_level runs/balance_mlp_isaac_s0/balance_policy.pt` to any script (default: the PID controller).

Isaac Lab's own runners also work for the balance task: `./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Junji-Lite2-Balance-v0` after adding `import junji_lite2.isaac` to that script (and this folder to `PYTHONPATH`).

### VLA models

```bash
python scripts/vla_server_example.py --checkpoint runs/bc_mixed_isaac_cnn/model_latest.pt --port 8000    # stands in for a VLA
python scripts/eval_vla.py --task mixed --num_envs 16 --image 120 160 --vla http://127.0.0.1:8000/act --hold 5
```

The server gets the picture, a sentence (`"drive to the red ball"`, `"follow the black line on the floor"`, ...) and the 13 numbers, and answers with a speed and a turn command. To test a real VLA (SmolVLA, GR00T, OpenVLA, ...), replace the `Policy` class in `vla_server_example.py` with code that calls it. `--hold 5` means the model decides twice a second; set it to what the model really manages.

Two things to know before spending GPU time:

- **A VLA will not drive Junji out of the box.** Public VLAs were trained on robot arms and output arm poses. It has to be fine-tuned on Junji data: `record_demos.py --image 120 160` records exactly that (picture, state, action, sentence). The files are plain `.npz`; converting them to the dataset format of the VLA you pick is not written yet.
- Only single-picture, single-sentence requests are supported. Models that need a history of frames must keep it in the server.

## Balance on MuJoCo (no Isaac, no GPU)

`--backend mujoco` runs the balance task on MuJoCo physics with the real URDF: real wheel-floor contact and rigid-body
dynamics, with the same motor, encoder, IMU, shoves, rewards and curriculum as the other back ends (they all come from
`core/logic.py`). It is closer to the robot than `lite` and runs on a laptop CPU (about 6,500 robot-steps per second per core).
Balance task only so far. Per-episode randomisation: body mass 0.85-1.2x (inertia scaled with it), centre of mass shifted,
wheel grip 0.5-1.3x, plus the motor, delay and IMU randomisation from `core/`.

```bash
python tests/test_mujoco.py                                                          # 4 tests, a few seconds
python scripts/eval.py --backend mujoco --task balance --num_envs 32 --policies zero pid    # firmware PID baseline
python scripts/train.py --backend mujoco --task balance --model mlp --num_envs 64 --iters 350 \
        --resume runs/balance_mlp_lite_600/model_latest.pt --run balance_mlp_mujoco_ft     # fine-tune a lite policy in MuJoCo
```

Watch it (live 3D window, or a saved animation if your machine has no display):

```bash
python scripts/view.py                                                   # the firmware PID, with random commands and shoves
python scripts/view.py --policy runs/balance_mlp_mujoco_ft/model_latest.pt   # a trained policy
python scripts/view.py --level 0                                         # calm
python scripts/view.py --policy runs/trained_mujoco_B/model_latest.pt --cmd 0.2 --camera fixed   # hold +0.2 m/s, no shoves, fixed camera (shows if it drives the right way)
python scripts/view.py --video junji.gif --seconds 8                     # no window: save a .gif (slow, about 1 min)
```
In the window, double-click the robot, then Ctrl + right-drag to shove it.

Results (MuJoCo, level 1.0 = full randomisation and shoves, 10 s episodes, 128+ episodes per row, seed 0, 7 Dec 2026).
With about 130 episodes a fall rate is only known to about +-3-4 points; differences smaller than that are noise.

| policy | weights | episodes | return | episode_s | fell_% | speed_err_m_s | turn_err_rad_s |
|---|---|---|---|---|---|---|---|
| zero (motors off) | 0 | 96 | 6.0 | 0.4 | 100.0 | 0.179 | 0.855 |
| pid (firmware) | 0 | 128 | 1283.8 | 9.8 | **5.5** | **0.102** | **0.164** |
| mlp trained 600 updates on `lite` only | 51205 | 128 | 660.4 | 7.9 | 34.4 | 0.232 | 0.419 |
| same, + 350 updates in MuJoCo (`balance_mlp_mujoco_ft`) | 51205 | 131 | 762.9 | 9.4 | 11.5 | 0.273 | 0.283 |
| same, + 650 more (`balance_mlp_mujoco_ft2`) | 51205 | 134 | 698.6 | 8.9 | 17.2 | 0.295 | 0.332 |

Reading it: MuJoCo is harder than `lite` (the PID falls 5-10 % here and 1.6 % in `lite`; the lite-trained policy 21-34 % here
and 8.6 % in `lite`), so a few minutes of fine-tuning in MuJoCo is worth it. The learned `mlp` still loses to the PID, mostly on
speed tracking, and its training std has collapsed to 0.07, which probably stalls PPO. `mlp_gru` has not been run on MuJoCo yet.

## PPO, reward and critic (what changed and what it did)

The trainer (`junji_lite2/ppo.py`) follows PPO (Schulman et al. 2017) and the practices of massively parallel RL (Rudin et al. 2021, which also gives the KL-adaptive learning rate; the privileged critic is the asymmetric actor-critic of Pinto et al. 2017, not something Rudin et al. describe):
clipped objective with GAE, short 24-step rollouts, a learning rate adapted to keep the policy's KL change per update near a target
(0.01, computed exactly for the Gaussian policy), time-outs bootstrapped rather than treated as falls, and separate actor and critic
networks clipped separately. Optional: rewards divided by the running std of the discounted return (`--no_reward_norm` turns it off).

- **Reward** (`RewardCfg` in `core/logic.py`): every weight is a setting. `--reward legacy` is the original; `--reward v2` adds a wide
  tracking term (so a 0.3 m/s speed error still has a slope, where the narrow original gives ~0), a narrow term for precision, and a
  stronger tilt penalty.
- **Privileged critic** (`--critic privileged`): the value network sees the simulator's true state, the current shove and the hidden
  randomisation (motor strength, delay, friction, battery sag, IMU bias; on MuJoCo also body mass, wheel grip and centre of mass). The
  policy never sees any of it, so nothing changes on the robot. Test: `tests/test_ppo.py` checks the policy output cannot depend on it.
- `scripts/ablate.py` trains each variant from scratch and scores it with `eval.py` at full difficulty.
- Options for fine-tuning a pre-trained policy (e.g. one that copied the PID): `PPOCfg.critic_warmup_iters` (only the critic learns for the
  first K updates) and `PPOCfg.freeze_norm` (the actor's input normaliser stops moving). Tested in `tests/test_ppo.py`; whether PPO
  fine-tuning actually helps a PID copy is still open (see the notebook, Part 11).
- Training no longer builds the robot's visual meshes (`look=False`): identical physics, about 8x less memory (`--backend mujoco`).
- **`notebooks/train_together.ipynb`**: the same steps by hand, cell by cell, with the PPO and Rudin et al. papers explained next to each step.

Variants: A = legacy reward + shared critic + no normalisation (the starting point); B = A + v2 reward; C = A + privileged critic;
D = A + reward normalisation; E = B + C + D; F = B + C.

Lite simulator, 400 updates from scratch, 2 seeds, mean over seeds (7 Dec - 10 Dec 2026). Seed-to-seed spread on `fell_%` is large
(variant A's two seeds: 7.8 % and 0.8 %), so only large gaps mean anything.

| variant | reached level 1.0 | fell_% | speed_err_m_s | turn_err_rad_s |
|---|---|---|---|---|
| A  original | 2/2, 1.46 M frames | 4.3 | 0.250 | 0.320 |
| B  v2 reward | 2/2, 1.28 M | **1.6** | 0.195 | 0.327 |
| C  privileged critic | 2/2, 1.51 M | 9.3 | **0.099** | 0.306 |
| D  reward normalisation | 0/2 | 100.0 | 0.403 | 0.311 |
| E  B + C + D | 2/2, 1.89 M | 7.4 | 0.114 | 0.348 |
| F  B + C | 2/2, 1.75 M | 11.1 | 0.137 | 0.497 |

Reading it: the privileged critic cuts speed error by about 60 % on both seeds; the v2 reward gives the fewest falls and reaches
full difficulty first; they do **not** add up (F is worse than B or C on falls and turning). Reward normalisation did not help (D failed
on both seeds; in the logs the exploration noise hit its floor within 80 updates). The cause is not proven.

### The same variants from scratch on MuJoCo (10 Dec 2026)

1500 updates (2.3 M frames, about 7 min on one CPU core) each, 1 seed, mlp, scored on 160 episodes at full difficulty, seed 7.
Re-scored on a second seed to check the fall rates; the PID was scored in the same run.

| policy | fell_% | speed_err_m_s | turn_err_rad_s | speed it reaches at command 0 / +0.2 / -0.2 m/s |
|---|---|---|---|---|
| pid (firmware) | 3.1 | **0.099** | **0.152** | 0.00 / +0.20 / -0.20 |
| A  original reward + shared critic | 5.0 | 0.333 | 0.310 | -0.22 / -0.25 / -0.16 |
| B  v2 reward | **0.6** | 0.347 | 0.261 | -0.02 / **-0.26 / +0.18** |
| C  privileged critic | 43.9 | 0.108 | 0.387 | -0.02 / +0.16 / -0.16 |

What this shows:
- Trained from scratch on MuJoCo, A and B stand about as well as the PID (earlier fine-tuned policy: 12-17 % falls).
- **A low fall rate hides a wrong controller.** B balances best but drives backwards when told to go forward (and the reverse); A drifts
  backwards even at zero command. Both therefore score a speed error worse than a robot that ignores commands (about 0.15).
  `scripts/check_tracking.py` shows it. Fall rate alone must never be the pass mark.
- C is the only learned policy that follows the command (0.108 m/s error, PID level) but it falls in 44 % of episodes, in the
  re-score too, although its training log said 80 % of episodes lasted the full time. Not explained yet.
- The cause of B's inverted response is not known. Next: start from the PID (behaviour cloning) so the command-to-speed mapping is right
  from the first update, then PPO; and a command-following test in the curriculum.

## Sample results (lite simulator, not Isaac)

From the built-in torch simulator, to show what the table looks like. 64 arenas, full difficulty, 120+ episodes.
The learned rows were trained **by imitation only** on 19,200 frames (5 minutes of expert driving), with no RL.

| policy | weights | episodes | return | episode_s | fell_% | ms_per_step | collided_% | avoid_goals | goto_goals | line_m | lost_line_% | follow_err_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expert | 0 | 132 | 151.6 | 27.9 | 0.0 | 0.42 | 11.4 | 4.97 | 5.41 | 6.47 | 0.0 | 0.069 |
| zero | 0 | 130 | 4.3 | 29.0 | 0.0 | 0.01 | 6.9 | 0.0 | 0.0 | -0.01 | 0.0 | 0.614 |
| imitation: mlp | 51717 | 121 | -8.9 | 5.0 | 0.0 | 0.42 | 79.3 | 0.91 | 0.04 | 1.07 | 100.0 | 0.156 |
| imitation: cnn_tiny | 13709 | 121 | 34.4 | 14.6 | 0.0 | 3.05 | 59.5 | 2.52 | 0.38 | 4.36 | 37.5 | 0.15 |
| imitation: cnn | 329397 | 121 | 46.4 | 13.8 | 0.0 | 9.8 | 71.9 | 2.41 | 0.13 | 6.15 | 12.5 | 0.112 |
| imitation: cnn_gru | 444853 | 120 | 19.4 | 11.1 | 0.0 | 10.47 | 74.2 | 1.91 | 0.13 | 3.31 | 65.2 | 0.337 |

Reading it: the blind `mlp` loses the line every time; the camera models follow it (the `cnn` for 6.2 m with 12 % lost) and reach about half the expert's goals in *avoid*. None of them finds the red ball yet (*goto* ≈ 0.1–0.4 goals), and most episodes still end in a collision: 5 minutes of imitation is not enough, which is what the RL stage is for. `episode_s` is the mean episode length (30 s = never crashed); `ms_per_step` is CPU time for all 64 robots at once.

## What was tested

| Check | Result |
|---|---|
| CAD: collisions between every pair of the 50 parts | 0 |
| MuJoCo, generated URDF + TT-motor model + PID: stand, 0.5 N push, drive ±0.2 m/s, turn 1 rad/s | no falls; speed and turn rate on target |
| MuJoCo, 20 randomised robots × 10 s (mass, centre of mass, grip, motor strength, delay, IMU bias) | 0 falls |
| `tests/test_core.py`: motor dead band and stall, encoder, frames, expert solves all four tasks with 0 falls, every model trains | 6 of 6 pass |
| PPO on the lite balance task | learns to stand the full 10 s at level 0 in 60 updates |
| Imitation + scoring pipeline on the lite camera tasks | table above |
| **Isaac Lab environments** | **not run** (written against the Isaac Lab 2.3.2 source; no Isaac machine was available) |
| Isaac Lab 3.0 beta / Isaac Sim 6.0 | not targeted: 3.0 reworked parts of the API these files use |

## Regenerate after a design change

```bash
cd designs/cad/junji_lite_v2
pip install cadquery trimesh fast-simplification
python check_lite_v2.py                                        # collisions: 0
python make_urdf_lite2.py ../../../ai/isaac/junji_lite_v2      # URDF, meshes, frames.json
cd ../../../ai/isaac/junji_lite_v2 && python tests/test_core.py && MUJOCO_GL=egl python sim_junji_lite_v2.py test
```

Isaac Lab converts the URDF to USD at every launch, so a regenerated URDF is picked up automatically.
