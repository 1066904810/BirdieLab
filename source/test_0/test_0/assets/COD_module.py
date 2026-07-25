# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""COD-2026 RoboMaster Balance robot asset configuration."""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg


# 当前文件所在目录：source/test_0/test_0/assets
_THIS_DIR = Path(__file__).resolve().parent

# COD 机器人 USD 目录
COD_MODULE_DIR = _THIS_DIR / "robot" / "COD-2026RoboMaster-Balance-Simulation_File" / "USD"

# COD 机器人 USD 文件路径
COD_USD_PATH = COD_MODULE_DIR / "COD-2026RoboMaster-Balance.usd"


# XML 中定义的所有关节
COD_ALL_JOINT_NAMES = [
    "Left_front_joint",
    "Left_front_child1_joint",
    "Left_front_child2_joint",
    "Left_front_child3_joint",
    "Left_rear_joint",
    "Left_rear_child1_joint",
    # "Left_Wheel_joint",
    "Right_front_joint",
    "Right_front_child1_joint",
    "Right_front_child2_joint",
    "Right_front_joint3_joint",
    "Right_rear_joint",
    "Right_rear_child1_joint",
    # "Right_Wheel_joint",
]

# XML <actuator> 中定义的 6 个主动关节
COD_ACTUATED_JOINT_NAMES = [
    "Left_front_joint",
    "Left_rear_joint",
    "Left_Wheel_joint",
    "Right_front_joint",
    "Right_rear_joint",
    "Right_Wheel_joint",
]

# 四个腿部/平衡机构主动关节
COD_LEG_ACTUATED_JOINT_NAMES = [
    "Left_front_joint",
    "Left_rear_joint",
    "Right_front_joint",
    "Right_rear_joint",
]

# 两个轮毂电机主动关节
COD_WHEEL_JOINT_NAMES = [
    "Left_Wheel_joint",
    "Right_Wheel_joint",
]

# XML 中存在但没有 actuator 的被动连杆关节
COD_PASSIVE_JOINT_NAMES = [
    "Left_front_child1_joint",
    "Left_front_child2_joint",
    "Left_front_child3_joint",
    "Left_rear_child1_joint",
    "Right_front_child1_joint",
    "Right_front_child2_joint",
    "Right_front_joint3_joint",
    "Right_rear_child1_joint",
]

# XML actuator 名称到 joint 名称的对应关系
COD_ACTUATOR_TO_JOINT = {
    "Left_front_joint_actuator": "Left_front_joint",
    "Left_rear_joint_actuator": "Left_rear_joint",
    "Left_Wheel_joint_actuator": "Left_Wheel_joint",
    "Right_front_joint_actuator": "Right_front_joint",
    "Right_rear_joint_actuator": "Right_rear_joint",
    "Right_Wheel_joint_actuator": "Right_Wheel_joint",
}

# XML 中用于闭环约束的 site。
# 注意：XML 文件没有 <sensor> 标签，这些 site 不是 sensor，
# 但可以作为后续 FrameTransformer / ContactSensor 等传感器配置的参考 frame。
COD_SITE_NAMES = [
    "Left_front_site1",
    "Left_front_site2",
    "Left_rear_site1",
    "Left_rear_site2",
    "Right_front_site1",
    "Right_front_site2",
    "Right_rear_site1",
    "Right_rear_site2",
]

# MJCF equality/connect 闭环约束名称
COD_EQUALITY_LOOP_NAMES = [
    "Left_loop1",
    "Left_loop2",
    "Right_loop1",
    "Right_loop2",
]


# COD 平衡机器人配置
COD_ROBOT_CFG = ArticulationCfg(
    # 定义加载方式：从 USD 文件加载机器人
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(COD_USD_PATH),
        # 启用接触传感器支持。注意：这不是 MJCF <sensor>，
        # 而是让刚体可以被 Isaac Lab ContactSensor 读取接触信息。
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=1,
        ),
    ),
    # 定义机器人初始状态
    init_state=ArticulationCfg.InitialStateCfg(
        # 初始放置高度，建议略高于地面，避免一开始穿模
        pos=(0.0, 0.0, 0.4),
        # 根据 XML 中所有关节名称设置初始关节位置
        joint_pos={
            # 左前连杆
            "Left_front_joint": 0.0,
            "Left_front_child1_joint": 0.0,
            "Left_front_child2_joint": 0.0,
            "Left_front_child3_joint": 0.0,
            # 左后连杆与左轮
            "Left_rear_joint": 0.0,
            "Left_rear_child1_joint": 0.0,
            "Left_Wheel_joint": 0.0,
            # 右前连杆
            "Right_front_joint": 0.0,
            "Right_front_child1_joint": 0.0,
            "Right_front_child2_joint": 0.0,
            "Right_front_joint3_joint": 0.0,
            # 右后连杆与右轮
            "Right_rear_joint": 0.0,
            "Right_rear_child1_joint": 0.0,
            "Right_Wheel_joint": 0.0,
        },
        # 所有关节初始速度为 0
        joint_vel={".*": 0.0},
    ),
    # 使用完整关节限位作为 reset 允许范围，避免单边 rear 限位将
    # 默认位置 -0.08/+0.08 rad 再夹紧到 -0.05*pi/+0.05*pi。
    soft_joint_pos_limit_factor=1.0,
    # 核心：执行器模型
    actuators={
        # 四个腿部/平衡机构主动关节，对应 XML 中：
        # Left_front_joint_actuator  -> Left_front_joint
        # Left_rear_joint_actuator   -> Left_rear_joint
        # Right_front_joint_actuator -> Right_front_joint
        # Right_rear_joint_actuator  -> Right_rear_joint
        "leg_actuators": DCMotorCfg(
            joint_names_expr=COD_LEG_ACTUATED_JOINT_NAMES,
            effort_limit=23.5,
            saturation_effort=23.5,
            velocity_limit=30.0,
            stiffness=30,
            damping=0.8,
            friction=0.01,
        ),
        # 左右轮电机，对应 XML 中：
        # Left_Wheel_joint_actuator  -> Left_Wheel_joint
        # Right_Wheel_joint_actuator -> Right_Wheel_joint
        "wheel_actuators": DCMotorCfg(
            joint_names_expr=COD_WHEEL_JOINT_NAMES,
            effort_limit=23.5,
            saturation_effort=23.5,
            velocity_limit=60.0,
            stiffness=0.0,
            damping=1.0,
            friction=0.01,
        ),
        # 被动连杆关节：XML 中有 joint，但没有 actuator。
        # 用 ImplicitActuatorCfg 注册这些 DOF，设置为近似自由/阻尼关节。
        "passive_linkage_joints": ImplicitActuatorCfg(
            joint_names_expr=COD_PASSIVE_JOINT_NAMES,
            effort_limit_sim=0.0,
            velocity_limit_sim=30.0,
            stiffness=0.0,
            damping=0.1,
            friction=0.0,
        ),
    },
)
