"""Robot numbers shared by every simulator back end. They come from the CAD through junji_lite_v2_frames.json
(written by designs/cad/junji_lite_v2/make_urdf_lite2.py), so nothing here is typed in twice."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

ASSET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
URDF_PATH = os.path.join(ASSET_DIR, "junji_lite_v2.urdf")
FRAMES_PATH = os.path.join(ASSET_DIR, "junji_lite_v2_frames.json")
G = 9.81


@dataclass
class RobotParams:
    wheel_radius: float
    track: float
    body_mass: float
    wheel_mass: float                 # one wheel
    com_height: float                 # body centre of mass above the axle
    com_forward: float
    body_pitch_inertia: float         # about the body centre of mass
    wheel_spin_inertia: float         # one wheel
    cam_pos: tuple[float, float, float]
    cam_pitch_down: float             # rad
    cam_hfov: float                   # rad
    cam_vfov: float                   # rad
    ultrasonic_pos: tuple[float, float, float]
    ultrasonic_max_range: float
    ultrasonic_cone: float            # rad, full cone
    encoder_edges_per_rev: int
    motor_kt_per_volt: float          # stall torque per volt [N*m/V]
    motor_w0_per_volt: float          # no-load speed per volt [rad/s/V]
    motor_max_volts: float
    motor_dead_band: float            # duty below which the wheel does not move
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def stall_torque(self) -> float:
        return self.motor_kt_per_volt * self.motor_max_volts

    @property
    def no_load_speed(self) -> float:
        return self.motor_w0_per_volt * self.motor_max_volts

    @property
    def axle_height(self) -> float:
        return self.wheel_radius

    @property
    def cam_height(self) -> float:
        return self.cam_pos[2] + self.wheel_radius


def load_params(path: str = FRAMES_PATH) -> RobotParams:
    d = json.load(open(path))
    cam, us, mot = d["camera"], d["ultrasonic"], d["motor"]
    return RobotParams(
        wheel_radius=d["wheel_radius_m"], track=d["track_m"], body_mass=d["body_mass_kg"], wheel_mass=d["wheel_mass_kg"],
        com_height=d["body_com_m"][2], com_forward=d["body_com_m"][0],
        body_pitch_inertia=d["body_pitch_inertia_kgm2"], wheel_spin_inertia=d["wheel_spin_inertia_kgm2"],
        cam_pos=tuple(cam["pos_m"]), cam_pitch_down=cam["pitch_down_rad"],
        cam_hfov=math.radians(cam["hfov_deg"]), cam_vfov=math.radians(cam["vfov_deg"]),
        ultrasonic_pos=tuple(us["pos_m"]), ultrasonic_max_range=us["max_range_m"], ultrasonic_cone=math.radians(us["cone_deg"]),
        encoder_edges_per_rev=d["encoder"]["edges_per_rev"],
        motor_kt_per_volt=mot["stall_torque_per_volt"], motor_w0_per_volt=mot["no_load_speed_per_volt"],
        motor_max_volts=mot["max_volts"], motor_dead_band=mot["dead_band_duty"], raw=d,
    )
