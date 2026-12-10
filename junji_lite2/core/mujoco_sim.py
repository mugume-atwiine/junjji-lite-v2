"""Junji Lite v2 balance environment on MuJoCo physics. No Isaac, no GPU needed.

Why it exists: MuJoCo uses the real robot description (the URDF made from the CAD), real contact between the
wheels and the floor, and real rigid-body dynamics. The 'lite' simulator is a textbook pendulum; Isaac Lab needs an
RTX GPU. This one runs on a laptop and is much closer to the robot than 'lite'.

It plugs in exactly like the other back ends. Observations, rewards, motor / encoder / IMU models, shoves and the
curriculum all come from BalanceLogic (logic.py); MuJoCo only supplies the robot's state and the physics:

    MujocoBalanceEnv   same observations and actions as Junji-Lite2-Balance-v0 and LiteBalanceEnv
    (camera tasks are not on this back end yet)

Speed: every robot is stepped from Python, so expect roughly 5-15 thousand control steps per second per CPU core.
"""
from __future__ import annotations

import copy
import math
import os
import tempfile

import mujoco
import numpy as np
import torch

from .lite_sim import _LiteEnv
from .logic import CONTROL_DT, CRITIC_DIM, BalanceCfg, BalanceLogic, RobotState
from .params import ASSET_DIR, URDF_PATH, RobotParams, load_params

PHYSICS_DT = 0.005                      # 200 Hz physics, 100 Hz control: the same as sim_junji_lite_v2.py and Isaac Lab
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
FLOOR_FRICTION = [0.9, 0.01, 0.001]
PHYS_DIM = 4          # extra privileged numbers from the physics: body mass, wheel grip, centre of mass x and z


def build_model(p: RobotParams, look: bool = False) -> mujoco.MjModel:
    """The robot (from the generated URDF) standing on a flat floor, with the ESP32-CAM camera.
    look=True adds a checker floor, sky and lights for the live viewer / videos; the physics is the same."""
    urdf = open(URDF_PATH).read().replace(
        '<robot name="junji_lite_v2">',
        '<robot name="junji_lite_v2">\n  <mujoco><compiler discardvisual="false" strippath="false" fusestatic="false"/></mujoco>')
    fd, tmp = tempfile.mkstemp(suffix=".urdf", dir=ASSET_DIR)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(urdf)
        spec = mujoco.MjSpec.from_file(tmp)
    finally:
        os.remove(tmp)
    spec.meshdir = ASSET_DIR
    spec.body("base_link").add_freejoint()
    spec.option.timestep = PHYSICS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if look:
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.86, 0.87, 0.89], rgb2=[0.78, 0.79, 0.81], width=512, height=512)
        mat = spec.add_material(name="floor", reflectance=0.02)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        mat.texrepeat = [12, 12]
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.93, 0.94, 0.96], rgb2=[0.62, 0.64, 0.68], width=512, height=512)
        spec.worldbody.add_light(pos=[0.6, -0.6, 1.5], dir=[-0.4, 0.4, -1], diffuse=[0.55, 0.55, 0.55], castshadow=True)
        spec.worldbody.add_light(pos=[-0.8, 0.5, 1.2], dir=[0.5, -0.3, -1], diffuse=[0.35, 0.35, 0.38], castshadow=False)
        spec.visual.headlight.ambient = [0.42, 0.42, 0.42]
        spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], friction=FLOOR_FRICTION,
                            **({"material": "floor"} if look else {}))
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:       # the meshes are for looking at; the physics uses the cylinders
            if not look:                                # training does not draw anything: drop them (about 40x less memory per robot)
                spec.delete(g)
                continue
            g.contype = g.conaffinity = 0
            g.group, g.mass, g.density = 1, 0, 0
        elif g.type != mujoco.mjtGeom.mjGEOM_PLANE:
            g.group = 3
            g.friction = FLOOR_FRICTION
    if not look:
        for mesh in list(spec.meshes):
            spec.delete(mesh)
    spec.body("camera_optical_frame").add_camera(name="esp32cam", quat=[0, 1, 0, 0], fovy=math.degrees(p.cam_vfov))
    for side in ("left", "right"):
        spec.joint(f"{side}_wheel_joint").armature = 2.0e-5
    return spec.compile()


class MujocoPhysics:
    """N robots, each with its own MjData (and its own MjModel copy when randomising mass / grip)."""

    def __init__(self, p: RobotParams, num_envs: int, randomize: bool = True, seed: int = 0, look: bool = False):
        self.p, self.n, self.randomize = p, num_envs, randomize
        self.rng = np.random.default_rng(seed)
        self.external_force = False         # True: leave xfrc_applied alone when no shove is active (mouse dragging in the viewer)
        self._pushed = np.zeros(num_envs, dtype=bool)
        base = build_model(p, look)
        self.models = [base] + [copy.copy(base) for _ in range(num_envs - 1)] if randomize else [base] * num_envs
        self.datas = [mujoco.MjData(m) for m in self.models]
        m = base
        self.base = m.body("base_link").id
        self.qa = np.array([m.jnt_qposadr[m.joint(f"{s}_wheel_joint").id] for s in ("left", "right")])
        self.va = np.array([m.jnt_dofadr[m.joint(f"{s}_wheel_joint").id] for s in ("left", "right")])
        self.wheel_geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER]
        self.nominal = dict(mass=m.body_mass[self.base], inertia=m.body_inertia[self.base].copy(),
                            ipos=m.body_ipos[self.base].copy(), friction=m.geom_friction[self.wheel_geoms, 0].copy())
        self.push = np.zeros(num_envs)
        self.hidden = np.zeros((num_envs, PHYS_DIM), dtype=np.float32)   # this episode's mass / grip / centre-of-mass draw, for the critic

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids, level: float = 1.0):
        for i in env_ids.tolist():
            m, d = self.models[i], self.datas[i]
            if self.randomize:                       # same ranges as the lite simulator and the MuJoCo check; scaled by level
                u = lambda lo, hi: 1.0 + level * (self.rng.uniform(lo, hi) - 1.0)
                k = u(0.85, 1.2)
                g = u(0.5, 1.3)
                m.body_mass[self.base] = self.nominal["mass"] * k
                m.body_inertia[self.base] = self.nominal["inertia"] * k
                shift = level * np.array([self.rng.uniform(-0.006, 0.006), 0.0, self.rng.uniform(-0.012, 0.015)])
                m.body_ipos[self.base] = self.nominal["ipos"] + shift
                m.geom_friction[self.wheel_geoms, 0] = self.nominal["friction"] * g
                mujoco.mj_setConst(m, d)
                self.hidden[i] = [k - 1.0, g - 1.0, shift[0] / 0.006, shift[2] / 0.015]
            mujoco.mj_resetData(m, d)
            lean = self.rng.uniform(-1, 1) * (0.03 + 0.12 * level)
            d.qpos[2] = self.p.wheel_radius + 0.001
            d.qpos[3:7] = [math.cos(lean / 2), 0.0, math.sin(lean / 2), 0.0]
            mujoco.mj_forward(m, d)
        self.push[env_ids.numpy()] = 0.0

    # ------------------------------------------------------------------ state
    @property
    def wheel_pos(self) -> torch.Tensor:
        return torch.from_numpy(np.stack([d.qpos[self.qa] for d in self.datas])).float()

    def wheel_vel(self) -> torch.Tensor:
        return torch.from_numpy(np.stack([d.qvel[self.va] for d in self.datas])).float()

    def state(self) -> RobotState:
        ds, b = self.datas, self.base
        R = np.stack([d.xmat[b] for d in ds]).reshape(-1, 3, 3)
        w_world = np.stack([d.cvel[b][:3] for d in ds])
        w_body = np.einsum("nji,nj->ni", R, w_world)                  # R^T w: angular velocity in the body frame
        pitch = np.arctan2(-R[:, 2, 0], R[:, 2, 2])                   # + = leaning forward
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])                      # + = turning left
        qv = np.stack([d.qvel[:2] for d in ds])
        v_fwd = qv[:, 0] * np.cos(yaw) + qv[:, 1] * np.sin(yaw)
        pos = np.stack([d.qpos[:2] for d in ds])
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()
        return RobotState(pitch=t(pitch), pitch_rate=t(w_body[:, 1]), yaw=t(yaw), yaw_rate=t(w_body[:, 2]),
                          wheel_pos=self.wheel_pos, wheel_vel=self.wheel_vel(), pos=t(pos), v_fwd=t(v_fwd))

    # ------------------------------------------------------------------ one physics step
    def step(self, torque: torch.Tensor, push: torch.Tensor):
        tq, f = torque.numpy(), push.numpy()
        for i, d in enumerate(self.datas):
            d.qfrc_applied[self.va] = tq[i]
            if f[i] != 0.0:                                           # a shove along the robot's forward axis, at its centre of mass
                yaw = math.atan2(d.xmat[self.base][3], d.xmat[self.base][0])
                d.xfrc_applied[self.base, 0] = f[i] * math.cos(yaw)
                d.xfrc_applied[self.base, 1] = f[i] * math.sin(yaw)
                self._pushed[i] = True
            elif self._pushed[i] or not self.external_force:
                d.xfrc_applied[self.base, :2] = 0.0
                self._pushed[i] = False
            mujoco.mj_step(self.models[i], d)


class MujocoBalanceEnv(_LiteEnv):
    def __init__(self, num_envs: int = 32, device="cpu", cfg: BalanceCfg | None = None, params: RobotParams | None = None, seed: int = 0, look: bool = False):
        self.cfg, self.p = cfg or BalanceCfg(), params or load_params()
        super().__init__(num_envs, device, self.cfg.episode_s, CONTROL_DT)
        if self.device.type != "cpu":
            raise ValueError("the MuJoCo back end runs on the CPU")
        self.logic = BalanceLogic(self.p, self.cfg, num_envs, self.device)
        self.phys = MujocoPhysics(self.p, num_envs, self.cfg.randomize, seed, look)
        self.obs_dim, self.act_dim, self.critic_dim = self.cfg.obs_dim, self.cfg.act_dim, CRITIC_DIM + PHYS_DIM

    def _obs(self):
        s = self.phys.state()
        priv = torch.cat([self.logic.privileged(s), torch.from_numpy(self.phys.hidden)], dim=1)
        return {"policy": self.logic.observe(s), "critic": priv}

    def _reset_idx(self, ids):
        self.phys.reset(ids, self.logic.level)
        self.logic.reset(ids, self.phys.wheel_pos[ids])
        self.episode_length_buf[ids] = 0

    def reset(self):
        self._reset_idx(torch.arange(self.num_envs))
        return self._obs(), {}

    def step(self, action: torch.Tensor):
        self.logic.pre_step(action)
        for _ in range(SUBSTEPS):
            self.phys.step(self.logic.torque(self.phys.wheel_vel()), self.logic.push)
        self.episode_length_buf += 1
        s = self.phys.state()
        rew, terminated, info = self.logic.reward_done(s)
        truncated = self.episode_length_buf >= self.max_episode_length
        self.extras = {"metrics": info}
        ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self._reset_idx(ids)
        return self._obs(), rew, terminated, truncated, self.extras
