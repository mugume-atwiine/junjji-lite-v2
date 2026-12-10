"""Junji Lite v2 in MuJoCo from the generated URDF: a check that needs no Isaac and no GPU.

    MUJOCO_GL=egl python sim_junji_lite_v2.py test            # balance, push, drive and turn with the TT-motor model
    MUJOCO_GL=egl python sim_junji_lite_v2.py images <dir>    # outside view + what the ESP32-CAM sees

It uses the same motor, encoder and balance-controller code as the Isaac Lab environments (junji_lite2/core),
so a pass here means those numbers are sane before any GPU time is spent.
"""
import math
import os
import sys

import mujoco
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from junji_lite2.core.balance import BalanceController, BalanceGains  # noqa: E402
from junji_lite2.core.encoder import SlotEncoder  # noqa: E402
from junji_lite2.core.motor import TTMotor  # noqa: E402
from junji_lite2.core.params import load_params  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "test"
P = load_params()
DT, CTRL_EVERY = 0.005, 2            # physics 200 Hz, control 100 Hz: the same as the Isaac Lab environments


def build(scene=False, randomize=False, seed=0):
    u = open(os.path.join(HERE, "junji_lite_v2.urdf")).read().replace(
        '<robot name="junji_lite_v2">',
        '<robot name="junji_lite_v2">\n  <mujoco><compiler discardvisual="false" strippath="false" fusestatic="false"/></mujoco>')
    tmp = os.path.join(HERE, "_mj.urdf")
    open(tmp, "w").write(u)
    spec = mujoco.MjSpec.from_file(tmp)
    os.remove(tmp)
    spec.meshdir = HERE
    spec.body("base_link").add_freejoint()
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                           rgb1=[0.86, 0.87, 0.89], rgb2=[0.78, 0.79, 0.81], width=512, height=512)
    mat = spec.add_material(name="floor", reflectance=0.02)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [12, 12]
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="floor", friction=[0.9, 0.01, 0.001])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.94, 0.96], rgb2=[0.62, 0.64, 0.68], width=512, height=512)
    spec.worldbody.add_light(pos=[0.6, -0.6, 1.5], dir=[-0.4, 0.4, -1], diffuse=[0.55, 0.55, 0.55], castshadow=True)
    spec.worldbody.add_light(pos=[-0.8, 0.5, 1.2], dir=[0.5, -0.3, -1], diffuse=[0.35, 0.35, 0.38], castshadow=False)
    spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            g.contype = g.conaffinity = 0
            g.group, g.mass, g.density = 1, 0, 0
        elif g.type != mujoco.mjtGeom.mjGEOM_PLANE:
            g.group = 3
            g.friction = [0.9, 0.01, 0.001]
    # the ESP32-CAM: MuJoCo cameras look along -z with +y up, the optical frame has z forward and y down
    spec.body("camera_optical_frame").add_camera(name="esp32cam", quat=[0, 1, 0, 0], fovy=math.degrees(P.cam_vfov))
    if scene:   # a few things to look at: a red target, a blue "person", a grey box and a black line on the floor
        wb = spec.worldbody
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.06, 0, 0], pos=[0.9, 0.15, 0.06], rgba=[0.9, 0.1, 0.1, 1])
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.09, 0.25, 0], pos=[1.3, -0.35, 0.25], rgba=[0.1, 0.25, 0.85, 1])
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], pos=[0.7, -0.3, 0.1], rgba=[0.5, 0.5, 0.52, 1])
        for k in range(12):
            a = 0.12 * k
            wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.0125, 0.001], pos=[0.25 + 0.15 * k * math.cos(a / 2), 0.02 * k * k * 0.15, 0.001],
                        euler=[0, 0, a], rgba=[0.03, 0.03, 0.03, 1], contype=0, conaffinity=0)
    for side in ("left", "right"):
        spec.joint(f"{side}_wheel_joint").armature = 2.0e-5
    m = spec.compile()
    if randomize:
        rng = np.random.default_rng(seed)
        b = m.body("base_link").id
        m.body_mass[b] *= rng.uniform(0.85, 1.2)
        m.body_ipos[b] += [rng.uniform(-0.006, 0.006), 0, rng.uniform(-0.012, 0.015)]
        for g in range(m.ngeom):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                m.geom_friction[g, 0] *= rng.uniform(0.5, 1.3)
    return m


class Rig:
    """One robot with the firmware-side models wrapped around the MuJoCo physics."""

    def __init__(self, m, randomize=False, gains=None, seed=0):
        torch.manual_seed(seed)
        self.m, self.d = m, mujoco.MjData(m)
        self.base = m.body("base_link").id
        self.qa = [m.jnt_qposadr[m.joint(f"{s}_wheel_joint").id] for s in ("left", "right")]
        self.va = [m.jnt_dofadr[m.joint(f"{s}_wheel_joint").id] for s in ("left", "right")]
        self.motor = TTMotor(P, 1, "cpu", randomize=randomize)
        self.enc = SlotEncoder(P.encoder_edges_per_rev, 1, "cpu")
        self.ctl = BalanceController(P, 1, "cpu", gains=gains)
        self.k = 0
        self.rng = np.random.default_rng(seed)
        self.bias = self.rng.uniform(-0.02, 0.02) if randomize else 0.0

    def reset(self, lean=0.0):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = P.wheel_radius + 0.001
        self.d.qpos[3:7] = [math.cos(lean / 2), 0, math.sin(lean / 2), 0]
        mujoco.mj_forward(self.m, self.d)
        ids = torch.tensor([0])
        self.motor.reset(ids)
        self.enc.reset(ids, self.wheel_angle())
        self.ctl.reset(ids)
        self.k = 0

    def wheel_angle(self):
        return torch.tensor([[self.d.qpos[a] for a in self.qa]], dtype=torch.float32)

    def state(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        pitch = math.atan2(-R[2, 0], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
        w_body = R.T @ self.d.cvel[self.base][:3]
        v_fwd = float(np.dot(self.d.qvel[:3], [math.cos(yaw), math.sin(yaw), 0]))
        return pitch, float(w_body[1]), float(w_body[2]), yaw, v_fwd

    def step(self, v_cmd=0.0, yaw_cmd=0.0, push=0.0):
        if self.k % CTRL_EVERY == 0:
            pitch, pitch_rate, yaw_rate, _, _ = self.state()
            w = self.enc.update(self.wheel_angle(), self.motor.duty)
            t = lambda x: torch.tensor([x], dtype=torch.float32)
            noise = self.rng.normal(0, 0.003)
            duty = self.ctl(t(pitch + self.bias + noise), t(pitch_rate + self.rng.normal(0, 0.02)), t(yaw_rate), w, t(v_cmd), t(yaw_cmd))
            self.motor.command(duty)
        omega = torch.tensor([[self.d.qvel[a] for a in self.va]], dtype=torch.float32)
        tau = self.motor.torque(omega)[0]
        self.d.qfrc_applied[:] = 0
        for i, a in enumerate(self.va):
            self.d.qfrc_applied[a] = float(tau[i])
        self.d.xfrc_applied[self.base, 0] = push
        mujoco.mj_step(self.m, self.d)
        self.k += 1


def run(rig, T, plan, lean=0.03):
    rig.reset(lean)
    mx, vs, ys = 0.0, [], []
    for k in range(int(T / DT)):
        t = k * DT
        rig.step(**plan(t))
        pitch, _, yaw_rate, _, v = rig.state()
        mx = max(mx, abs(pitch))
        if abs(pitch) > 0.8:
            return dict(fell=True, t=t, max_pitch=mx, v=float("nan"), yaw_rate=float("nan"))
        if t > T * 0.6:
            vs.append(v)
            ys.append(yaw_rate)
    return dict(fell=False, t=T, max_pitch=mx, v=float(np.mean(vs)), yaw_rate=float(np.mean(ys)))


SCENES = [
    ("stand", 8.0, lambda t: dict()),
    ("push 0.5 N for 0.2 s", 8.0, lambda t: dict(push=0.5 if 3.0 < t < 3.2 else 0.0)),
    ("drive 0.20 m/s", 10.0, lambda t: dict(v_cmd=0.20 if t > 1 else 0.0)),
    ("drive -0.15 m/s", 10.0, lambda t: dict(v_cmd=-0.15 if t > 1 else 0.0)),
    ("turn 1.0 rad/s", 8.0, lambda t: dict(yaw_cmd=1.0 if t > 1 else 0.0)),
    ("drive 0.2 + turn 0.8", 10.0, lambda t: dict(v_cmd=0.2 if t > 1 else 0.0, yaw_cmd=0.8 if t > 1 else 0.0)),
]

if MODE == "test":
    m = build()
    print(f"total mass {sum(m.body_mass)*1000:.0f} g, wheel radius {P.wheel_radius*1000:.1f} mm, track {P.track*1000:.0f} mm, "
          f"camera {P.cam_height*1000:.0f} mm above the floor looking {math.degrees(P.cam_pitch_down):.0f} deg down")
    print(f"TT motor model: stall {P.stall_torque:.3f} N*m, no-load {P.no_load_speed:.1f} rad/s, dead band {P.motor_dead_band:.0%}")
    rig = Rig(m)
    rig.reset(0.05)
    for _ in range(int(3 / DT)):
        rig.d.qfrc_applied[:] = 0
        mujoco.mj_step(m, rig.d)
    print("no control for 3 s: fell =", abs(rig.state()[0]) > 0.8)
    ok = True
    for name, T, plan in SCENES:
        r = run(rig, T, plan)
        ok &= not r["fell"]
        print(f"  {name:22s} fell {str(r['fell']):5s} | max lean {math.degrees(r['max_pitch']):5.1f} deg | "
              f"speed {r['v']:+.2f} m/s | turn {r['yaw_rate']:+.2f} rad/s")
    falls = 0
    for seed in range(20):
        rig = Rig(build(randomize=True, seed=seed), randomize=True, seed=seed)
        r = run(rig, 10.0, lambda t: dict(v_cmd=0.15 if 2 < t < 6 else 0.0, yaw_cmd=0.8 if 4 < t < 8 else 0.0,
                                         push=0.4 if 8.0 < t < 8.2 else 0.0), lean=0.05)
        falls += r["fell"]
    print(f"randomised robot (mass, centre of mass, friction, motor strength, delay, IMU bias), 20 trials x 10 s: {falls} falls")
    print("PASS" if ok and falls <= 2 else "CHECK THE NUMBERS")
    sys.exit(0 if ok else 1)

if MODE == "images":
    from PIL import Image
    out = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(out, exist_ok=True)
    m = build(scene=True)
    rig = Rig(m)
    rig.reset(0.0)
    for _ in range(int(2 / DT)):
        rig.step()
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    ren = mujoco.Renderer(m, 960, 1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [rig.d.qpos[0], rig.d.qpos[1], 0.12]
    for name, az, el, dist in (("hero", 140, -12, 0.62), ("front", 180, -5, 0.6), ("side", 90, -5, 0.6), ("back", 20, -10, 0.62)):
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        ren.update_scene(rig.d, camera=cam, scene_option=opt)
        Image.fromarray(ren.render()).save(os.path.join(out, f"junji_lite_v2_{name}.png"))
    ren2 = mujoco.Renderer(m, 240, 320)       # QVGA, the frame size the ESP32-CAM streams
    ren2.update_scene(rig.d, camera="esp32cam", scene_option=opt)
    Image.fromarray(ren2.render()).resize((640, 480), Image.NEAREST).save(os.path.join(out, "junji_lite_v2_camera_view.png"))
    print("wrote images to", out)
