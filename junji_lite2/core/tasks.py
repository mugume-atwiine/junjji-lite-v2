"""The four camera tasks, as 2-D geometry in each environment's own frame (x, y on the floor, metres).

    avoid   drive to a goal given as a direction and distance, around obstacles only the camera (and sonar) can see
    goto    find the red target with the camera and drive to it
    line    follow the black line on the floor (a closed, wobbly loop)
    follow  stay 0.6 m behind the blue "person" as it walks around

This file owns the layout of every arena, the rewards, the end-of-episode rules, the simulated HC-SR04 and a
scripted expert that can see everything (used to record demonstrations and as a baseline).
It is pure torch with no simulator imports, so Isaac Lab and the torch 'lite' simulator run identical tasks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

TASKS = ("avoid", "goto", "line", "follow")
INSTRUCTIONS = {      # what a vision-language-action model is told
    "avoid": "drive to the goal without hitting anything",
    "goto": "drive to the red ball",
    "line": "follow the black line on the floor",
    "follow": "follow the blue person",
}


@dataclass
class TaskCfg:
    task: str = "mixed"                  # one of TASKS, or "mixed" (each environment gets its own task)
    dt: float = 0.1                      # one camera-policy step
    arena: float = 1.5                   # half the side of the square arena: 3 x 3 m
    wall_height: float = 0.4
    robot_radius: float = 0.10
    obstacle_radius: tuple = (0.08, 0.10, 0.12, 0.08, 0.10, 0.14)
    obstacle_height: tuple = (0.20, 0.30, 0.25, 0.40, 0.15, 0.30)
    target_radius: float = 0.06
    person_radius: float = 0.09
    person_height: float = 0.50
    line_tiles: int = 24
    line_radius: float = 0.80
    line_width: float = 0.025
    follow_distance: float = 0.60
    goal_tolerance: float = 0.25
    v_max: float = 0.30                  # m/s, the largest speed command
    yaw_max: float = 1.5                 # rad/s, the largest turn command
    # rewards
    w_progress: float = 20.0             # per metre towards the goal / along the line
    w_success: float = 5.0
    w_collision: float = -5.0
    w_fall: float = -10.0
    w_line_error: float = -1.0
    w_smooth: float = -0.05

    @property
    def num_obstacles(self) -> int:
        return len(self.obstacle_radius)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class TaskWorld:
    def __init__(self, cfg: TaskCfg, num_envs: int, device):
        self.cfg, self.n, self.device = cfg, num_envs, device
        K, T = cfg.num_obstacles, cfg.line_tiles
        z = lambda *s: torch.zeros(*s, device=device)
        if cfg.task == "mixed":
            self.task_id = torch.arange(num_envs, device=device) % len(TASKS)
        else:
            self.task_id = torch.full((num_envs,), TASKS.index(cfg.task), device=device, dtype=torch.long)
        self.obst_xy, self.obst_active = z(num_envs, K, 2), torch.zeros(num_envs, K, dtype=torch.bool, device=device)
        self.obst_r = torch.tensor(cfg.obstacle_radius, device=device)
        self.goal_xy = z(num_envs, 2)
        self.loop_c, self.loop_r0 = z(num_envs, 2), torch.full((num_envs,), cfg.line_radius, device=device)
        self.loop_a, self.loop_p = z(num_envs, 2), z(num_envs, 2)
        self.loop_dir = torch.ones(num_envs, device=device)
        self.per_c, self.per_amp, self.per_w, self.per_ph = z(num_envs, 2), z(num_envs, 2), z(num_envs, 2), z(num_envs, 2)
        self.t = z(num_envs)
        self.prev_d, self.prev_phi = z(num_envs), z(num_envs)
        self.tile_phi = torch.arange(T, device=device) * (2 * math.pi / T)
        # running totals for evaluation, cleared on reset
        self.successes, self.line_m, self.follow_err, self.steps = z(num_envs), z(num_envs), z(num_envs), z(num_envs)

    # ------------------------------------------------------------------ helpers
    def is_task(self, name: str) -> torch.Tensor:
        return self.task_id == TASKS.index(name)

    def loop_radius(self, phi: torch.Tensor, ids=slice(None)) -> torch.Tensor:
        a, p = self.loop_a[ids], self.loop_p[ids]
        if phi.dim() == 2:
            a, p = a.unsqueeze(1), p.unsqueeze(1)
            r0 = self.loop_r0[ids].unsqueeze(1)
        else:
            r0 = self.loop_r0[ids]
        return r0 * (1 + a[..., 0] * torch.cos(2 * phi + p[..., 0]) + a[..., 1] * torch.cos(3 * phi + p[..., 1]))

    def loop_point(self, phi: torch.Tensor, ids=slice(None)) -> torch.Tensor:
        r = self.loop_radius(phi, ids)
        c = self.loop_c[ids]
        if phi.dim() == 2:
            c = c.unsqueeze(1)
        return c + torch.stack([r * torch.cos(phi), r * torch.sin(phi)], dim=-1)

    def loop_tangent_yaw(self, phi: torch.Tensor, ids=slice(None)) -> torch.Tensor:
        e = 1e-3
        d = self.loop_point(phi + e, ids) - self.loop_point(phi - e, ids)
        yaw = torch.atan2(d[..., 1], d[..., 0])
        back = self.loop_dir[ids] < 0
        if phi.dim() == 2:
            back = back.unsqueeze(1)
        return torch.where(back, wrap(yaw + math.pi), yaw)

    def person_xy(self) -> torch.Tensor:
        return self.per_c + self.per_amp * torch.sin(self.per_w * self.t.unsqueeze(1) + self.per_ph)

    def _free_point(self, ids, away_from: torch.Tensor, min_dist: float, half: float, tries: int = 12) -> torch.Tensor:
        """A random point at least min_dist from `away_from` and clear of the active obstacles (first try that fits)."""
        n = len(ids)
        cand = (torch.rand(n, tries, 2, device=self.device) * 2 - 1) * half
        ok = (cand - away_from.unsqueeze(1)).norm(dim=-1) > min_dist
        d = (cand.unsqueeze(2) - self.obst_xy[ids].unsqueeze(1)).norm(dim=-1)             # (n, tries, K)
        clear = (d > (self.obst_r + 0.2)) | ~self.obst_active[ids].unsqueeze(1)
        ok &= clear.all(dim=-1)
        first = torch.argmax(ok.float(), dim=1)
        return cand[torch.arange(n, device=self.device), first]

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids: torch.Tensor, level: float = 1.0) -> torch.Tensor:
        """Lay out the arenas of env_ids. Returns the robot's start pose (x, y, yaw), shape (len(env_ids), 3)."""
        cfg, dev, n = self.cfg, self.device, len(env_ids)
        K = cfg.num_obstacles
        rnd = lambda *s: torch.rand(*s, device=dev)
        tid = self.task_id[env_ids]
        start = torch.zeros(n, 3, device=dev)
        start[:, :2] = (rnd(n, 2) * 2 - 1) * 0.9
        start[:, 2] = (rnd(n) * 2 - 1) * math.pi

        # the line: a loop round the middle; the robot starts on it, facing along it
        self.loop_c[env_ids] = (rnd(n, 2) * 2 - 1) * 0.15
        self.loop_r0[env_ids] = cfg.line_radius * (0.9 + 0.2 * rnd(n))
        self.loop_a[env_ids] = rnd(n, 2) * 0.12 * level
        self.loop_p[env_ids] = rnd(n, 2) * 2 * math.pi
        self.loop_dir[env_ids] = torch.where(rnd(n) < 0.5, -1.0, 1.0)
        phi0 = rnd(n) * 2 * math.pi
        on_line = tid == TASKS.index("line")
        start[on_line, :2] = self.loop_point(phi0, env_ids)[on_line]
        start[on_line, 2] = self.loop_tangent_yaw(phi0, env_ids)[on_line]
        self.prev_phi[env_ids] = phi0

        # the person: a smooth wander; the robot starts 0.8 m behind it, facing it
        self.per_c[env_ids] = (rnd(n, 2) * 2 - 1) * 0.2
        self.per_amp[env_ids] = 0.5 + 0.5 * rnd(n, 2)
        speed = 0.10 + 0.15 * level * rnd(n, 1)                                          # peak walking speed, m/s
        self.per_w[env_ids] = speed / self.per_amp[env_ids] * (0.7 + 0.6 * rnd(n, 2))
        self.per_ph[env_ids] = rnd(n, 2) * 2 * math.pi
        self.t[env_ids] = 0.0
        follow = tid == TASKS.index("follow")
        per = self.person_xy()[env_ids]
        ang = rnd(n) * 2 * math.pi
        behind = per + 0.8 * torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
        behind = behind.clamp(-cfg.arena + 0.3, cfg.arena - 0.3)
        start[follow, :2] = behind[follow]
        start[follow, 2] = torch.atan2(per[:, 1] - behind[:, 1], per[:, 0] - behind[:, 0])[follow]

        # obstacles: more of them as the level rises; none on the line
        per_task = torch.tensor([2 + round(4 * level), round(3 * level), 0, round(2 * level)], device=dev)
        count = per_task[tid].clamp(max=K)
        self.obst_active[env_ids] = torch.arange(K, device=dev).unsqueeze(0) < count.unsqueeze(1)
        cand = (rnd(n, K, 10, 2) * 2 - 1) * (cfg.arena - 0.3)
        ok = (cand - start[:, None, None, :2]).norm(dim=-1) > 0.45
        ok &= ((cand - per[:, None, None, :]).norm(dim=-1) > 0.45) | ~follow[:, None, None]
        first = torch.argmax(ok.float(), dim=2)
        self.obst_xy[env_ids] = torch.gather(cand, 2, first[..., None, None].expand(n, K, 1, 2)).squeeze(2)

        # the goal (avoid) or the red target (goto)
        self.goal_xy[env_ids] = self._free_point(env_ids, start[:, :2], 1.0, cfg.arena - 0.35)
        self.prev_d[env_ids] = (self.goal_xy[env_ids] - start[:, :2]).norm(dim=-1)
        for buf in (self.successes, self.line_m, self.follow_err, self.steps):
            buf[env_ids] = 0.0
        return start

    # ------------------------------------------------------------------ what the simulator has to draw
    def layout(self) -> dict:
        cfg = self.cfg
        tiles = self.loop_point(self.tile_phi.unsqueeze(0).expand(self.n, -1))
        tyaw = self.loop_tangent_yaw(self.tile_phi.unsqueeze(0).expand(self.n, -1))
        return {
            "obst_xy": self.obst_xy, "obst_active": self.obst_active,
            "target_xy": self.goal_xy, "target_active": self.is_task("goto"),
            "person_xy": self.person_xy(), "person_active": self.is_task("follow"),
            "tile_xy": tiles, "tile_yaw": tyaw, "tile_active": self.is_task("line"),
            "tile_length": 2 * math.pi * cfg.line_radius * 1.25 / cfg.line_tiles,
        }

    # ------------------------------------------------------------------ HC-SR04
    def ultrasonic(self, pos: torch.Tensor, yaw: torch.Tensor, max_range: float = 4.0, cone: float = 0.26,
                   forward_offset: float = 0.033) -> torch.Tensor:
        """Range to the nearest thing inside the sonar cone, metres, shape (N,)."""
        cfg = self.cfg
        ang = yaw.unsqueeze(1) + torch.tensor([-cone / 2, 0.0, cone / 2], device=self.device)          # (N, 3)
        u = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)                                      # (N, 3, 2)
        o = pos + forward_offset * torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)               # (N, 2)
        c = torch.cat([self.obst_xy, self.goal_xy.unsqueeze(1), self.person_xy().unsqueeze(1)], dim=1)  # (N, K+2, 2)
        r = torch.cat([self.obst_r, torch.tensor([cfg.target_radius, cfg.person_radius], device=self.device)])
        act = torch.cat([self.obst_active, self.is_task("goto").unsqueeze(1), self.is_task("follow").unsqueeze(1)], dim=1)
        m = c.unsqueeze(1) - o[:, None, None, :]                                                      # (N, 1, M, 2)
        tp = (m * u.unsqueeze(2)).sum(-1)                                                             # (N, 3, M)
        d2 = (m * m).sum(-1) - tp * tp
        hit = (d2 <= r * r) & (tp > 0) & act.unsqueeze(1)
        t = torch.where(hit, tp - torch.sqrt((r * r - d2).clamp(min=0)), torch.full_like(tp, max_range))
        best = t.clamp(min=0.0).amin(dim=(1, 2))
        A = cfg.arena
        tw = torch.where(u.abs() > 1e-6, (torch.sign(u) * A - o.unsqueeze(1)) / u, torch.full_like(u, max_range))
        best = torch.minimum(best, tw.amin(dim=(1, 2)))
        return best.clamp(0.02, max_range)

    # ------------------------------------------------------------------ one policy step
    def step(self, pos: torch.Tensor, yaw: torch.Tensor, fallen: torch.Tensor, action: torch.Tensor,
             prev_action: torch.Tensor):
        """Advance the task by one policy step. Returns (reward, terminated, info)."""
        cfg = self.cfg
        self.t += cfg.dt
        self.steps += 1
        rew = cfg.w_smooth * (action - prev_action).square().sum(dim=1)
        fwd = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)

        d_obst = (pos.unsqueeze(1) - self.obst_xy).norm(dim=-1) - self.obst_r - cfg.robot_radius
        hit = ((d_obst < 0) & self.obst_active).any(dim=1)
        hit |= (pos.abs() > cfg.arena - cfg.robot_radius).any(dim=1)

        # avoid + goto: progress towards the goal, a bonus on arrival, then a new goal
        to_goal = self.goal_xy - pos
        d = to_goal.norm(dim=-1)
        nav = self.is_task("avoid") | self.is_task("goto")
        rew += torch.where(nav, cfg.w_progress * (self.prev_d - d), torch.zeros_like(d))
        facing = (to_goal * fwd).sum(-1) / d.clamp(min=1e-3)
        rew += torch.where(self.is_task("goto"), 0.05 * facing, torch.zeros_like(d))
        arrived = nav & (d < cfg.goal_tolerance) & ~hit & ~fallen
        rew += arrived.float() * cfg.w_success
        self.successes += arrived.float()
        ids = arrived.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self.goal_xy[ids] = self._free_point(ids, pos[ids], 0.8, cfg.arena - 0.35)
            d[ids] = (self.goal_xy[ids] - pos[ids]).norm(dim=-1)
        self.prev_d = d

        # line: metres travelled along the loop, minus how far off it we are
        rel = pos - self.loop_c
        phi = torch.atan2(rel[:, 1], rel[:, 0])
        err = rel.norm(dim=-1) - self.loop_radius(phi)
        along = self.loop_dir * wrap(phi - self.prev_phi) * self.loop_r0
        self.prev_phi = phi
        line = self.is_task("line")
        rew += torch.where(line, cfg.w_progress * along + cfg.w_line_error * (err.abs() / 0.1).clamp(max=2.0), torch.zeros_like(d))
        lost = line & (err.abs() > 0.35)
        self.line_m += torch.where(line, along, torch.zeros_like(d))

        # follow: keep the set distance, keep the person in front
        to_per = self.person_xy() - pos
        dp = to_per.norm(dim=-1)
        ahead = (to_per * fwd).sum(-1) / dp.clamp(min=1e-3)
        follow = self.is_task("follow")
        r_follow = torch.exp(-((dp - cfg.follow_distance) / 0.25) ** 2) * (0.5 + 0.5 * ahead)
        rew += torch.where(follow, r_follow, torch.zeros_like(d))
        hit |= follow & (dp < cfg.person_radius + cfg.robot_radius)
        self.follow_err += torch.where(follow, (dp - cfg.follow_distance).abs(), torch.zeros_like(d))

        rew += hit.float() * cfg.w_collision + fallen.float() * cfg.w_fall + lost.float() * (cfg.w_collision / 2)
        terminated = hit | fallen | lost
        info = {"collision": hit, "fallen": fallen, "lost_line": lost, "arrived": arrived}
        return rew, terminated, info

    def goal_vector(self, pos: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """The goal in the robot's own frame (forward, left), scaled to about [-1, 1]. Zero unless the task is 'avoid'."""
        d = self.goal_xy - pos
        c, s = torch.cos(yaw), torch.sin(yaw)
        v = torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], dim=1) / 2.0
        return torch.where(self.is_task("avoid").unsqueeze(1), v.clamp(-1.5, 1.5), torch.zeros_like(v))

    def metrics(self) -> dict:
        """Per-environment running scores since the last reset (for the comparison table)."""
        steps = self.steps.clamp(min=1)
        return {"goals_reached": self.successes, "line_metres": self.line_m, "follow_error_m": self.follow_err / steps}

    # ------------------------------------------------------------------ scripted expert (sees everything)
    def expert(self, pos: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """Speed and turn commands in [-1, 1] (x v_max, x yaw_max) from the true layout."""
        cfg = self.cfg
        # where to head for
        rel = pos - self.loop_c
        phi = torch.atan2(rel[:, 1], rel[:, 0])
        ahead_phi = phi + self.loop_dir * 0.30 / self.loop_r0
        line_pt = self.loop_point(ahead_phi)
        per = self.person_xy()
        aim = torch.where(self.is_task("line").unsqueeze(1), line_pt, self.goal_xy)
        aim = torch.where(self.is_task("follow").unsqueeze(1), per, aim)
        want = aim - pos
        dist = want.norm(dim=-1)
        want = want / dist.clamp(min=1e-3).unsqueeze(1)
        # push away from obstacles and walls, and slide round them
        away = pos.unsqueeze(1) - self.obst_xy
        d_c = away.norm(dim=-1)
        gap = d_c - self.obst_r - cfg.robot_radius
        w = ((0.35 - gap) / 0.35).clamp(0, 1) ** 2 * self.obst_active.float()
        n_hat = away / d_c.clamp(min=1e-3).unsqueeze(-1)
        tang = torch.stack([-n_hat[..., 1], n_hat[..., 0]], dim=-1)
        side = torch.sign((tang * want.unsqueeze(1)).sum(-1, keepdim=True))
        side = torch.where(side == 0, torch.ones_like(side), side)
        push = (w.unsqueeze(-1) * (1.2 * n_hat + 1.5 * side * tang)).sum(dim=1)
        wall = ((pos.abs() - (cfg.arena - 0.35)) / 0.25).clamp(0, 1) * -torch.sign(pos)
        head = want + push + 1.5 * wall
        bearing = wrap(torch.atan2(head[:, 1], head[:, 0]) - yaw)
        v = torch.cos(bearing).clamp(min=0.0) * (dist / 0.3).clamp(0.3, 1.0)
        v = torch.where(self.is_task("line"), torch.cos(bearing).clamp(min=0.2) * 0.7, v)
        v_follow = (1.5 * (dist - cfg.follow_distance) / cfg.v_max).clamp(-0.5, 1.0) * torch.cos(bearing).clamp(min=0.0)
        v = torch.where(self.is_task("follow"), v_follow, v)
        yaw_cmd = (2.5 * bearing / cfg.yaw_max).clamp(-1.0, 1.0)
        return torch.stack([v.clamp(-1.0, 1.0), yaw_cmd], dim=1)


# Colours, shared by Isaac Lab and the lite renderer so a policy sees the same world in both.
COLORS = {
    "floor": (0.74, 0.71, 0.66), "wall": (0.86, 0.83, 0.76), "room": (0.55, 0.60, 0.66), "line": (0.04, 0.04, 0.04),
    "target": (0.90, 0.08, 0.08), "person": (0.08, 0.22, 0.85),
    "obstacles": ((0.50, 0.50, 0.52), (0.32, 0.55, 0.34), (0.60, 0.44, 0.28), (0.82, 0.76, 0.30), (0.38, 0.38, 0.44), (0.72, 0.72, 0.74)),
}
