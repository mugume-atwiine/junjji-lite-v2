"""Isaac Lab articulation config for Junji Lite v2: a two-wheel balancer with TT motors and an ESP32-CAM.

Written for Isaac Lab 2.3 (Isaac Sim 5.x). The URDF comes from the CAD (designs/cad/junji_lite_v2/make_urdf_lite2.py).

Joints: left_wheel_joint, right_wheel_joint (continuous, axis +y, positive = drive forward).
The wheels are driven by TORQUE. The torque does not come from an Isaac actuator model: the environments compute
it with junji_lite2/core/motor.py (TT motor + ZK-5AD: dead band, torque-speed line, delay), so the actuator
here is a plain pass-through with no gains.
"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from ..core.params import URDF_PATH, load_params

PARAMS = load_params()

JUNJI_LITE_V2_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=URDF_PATH,
        fix_base=False,
        merge_fixed_joints=True,           # the sensor frames are massless; their poses come from junji_lite_v2_frames.json
        make_instanceable=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="none",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, max_depenetration_velocity=1.0, max_angular_velocity=200.0
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=2
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, PARAMS.wheel_radius + 0.001),       # base origin = middle of the wheel axle
        joint_pos={".*_wheel_joint": 0.0},
    ),
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            stiffness=0.0, damping=0.0,
            effort_limit_sim=0.2, velocity_limit_sim=60.0,
            armature=2.0e-5,               # reflected rotor inertia (estimate)
            friction=0.0,                  # gearbox friction is in core/motor.py
        ),
    },
)
WHEEL_JOINTS = ["left_wheel_joint", "right_wheel_joint"]
FLOOR_MATERIAL = sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.9, friction_combine_mode="max")
