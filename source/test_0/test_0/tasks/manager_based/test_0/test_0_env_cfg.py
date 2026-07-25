# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math  # 导入数学库，用于 pi、sqrt 等数学常量和函数。

import isaaclab.sim as sim_utils  # 导入 Isaac Lab 仿真工具模块并命名为 sim_utils。
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # 导入机器人关节体配置和基础资产配置类。
from isaaclab.envs import ManagerBasedRLEnvCfg  # 导入基于 Manager 的强化学习环境配置基类。
from isaaclab.managers import CurriculumTermCfg as CurrTerm  # 导入课程学习项配置类并简写为 CurrTerm。
from isaaclab.managers import EventTermCfg as EventTerm  # 导入事件项配置类并简写为 EventTerm。
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # 导入观测组配置类并简写为 ObsGroup。
from isaaclab.managers import ObservationTermCfg as ObsTerm  # 导入观测项配置类并简写为 ObsTerm。
from isaaclab.managers import RewardTermCfg as RewTerm  # 导入奖励项配置类并简写为 RewTerm。
from isaaclab.managers import SceneEntityCfg  # 导入场景实体选择配置，用于指定资产、关节或刚体。
from isaaclab.managers import TerminationTermCfg as DoneTerm  # 导入终止条件配置类并简写为 DoneTerm。
from isaaclab.scene import InteractiveSceneCfg  # 导入交互式场景配置基类。
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.sensors import ContactSensorCfg  # 导入接触传感器配置类。
from isaaclab.utils import configclass  # 导入配置类装饰器。
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR  # 导入 Isaac 与 Isaac Lab 的 Nucleus 资源目录常量。
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise  # 导入均匀加性噪声配置并简写为 Unoise。

from test_0.assets.COD_module import COD_ROBOT_CFG as ROBOT_CFG  # 导入 COD 机器人配置并命名为 ROBOT_CFG。

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp  # 导入官方速度跟踪 MDP 函数集合。
from . import mdp as custom_mdp  # 导入当前任务目录下的自定义 MDP 函数集合。


##
# COD robot names from model
##

BASE_BODY_NAME = "base_link"  # 定义机器人主体刚体名称。

# XML 中 6 个 actuator 对应的主动关节：
# Left_front_joint_actuator  -> Left_front_joint
# Left_rear_joint_actuator   -> Left_rear_joint
# Left_Wheel_joint_actuator  -> Left_Wheel_joint
# Right_front_joint_actuator -> Right_front_joint
# Right_rear_joint_actuator  -> Right_rear_joint
# Right_Wheel_joint_actuator -> Right_Wheel_joint
COD_ACTUATED_JOINT_NAMES = [  # 定义全部主动关节名称列表。
    "Left_front_joint",  # 左前腿关节名称。
    "Left_rear_joint",  # 左后腿关节名称。
    "Left_Wheel_joint",  # 左轮关节名称。
    "Right_front_joint",  # 右前腿关节名称。
    "Right_rear_joint",  # 右后腿关节名称。
    "Right_Wheel_joint",  # 右轮关节名称。
]

COD_LEG_ACTUATED_JOINT_NAMES = [  # 定义腿部主动关节名称列表。
    "Left_front_joint",  # 左前腿关节名称。
    "Left_rear_joint",  # 左后腿关节名称。
    "Right_front_joint",  # 右前腿关节名称。
    "Right_rear_joint",  # 右后腿关节名称。
]

COD_WHEEL_JOINT_NAMES = [  # 定义轮子关节名称列表。
    "Left_Wheel_joint",  # 左轮关节名称。
    "Right_Wheel_joint",  # 右轮关节名称。
]

# XML 中所有关节，观测可以读取这些关节的位置/速度。
COD_ALL_JOINT_NAMES = [  # 定义全部关节名称列表。
    "Left_front_joint",  # 左前腿关节名称。
    "Left_front_child1_joint",  # 左前腿第 1 个子关节名称。
    "Left_front_child2_joint",  # 左前腿第 2 个子关节名称。
    "Left_front_child3_joint",  # 左前腿第 3 个子关节名称。
    "Left_rear_joint",  # 左后腿关节名称。
    "Left_rear_child1_joint",  # 左后腿子关节名称。
    "Left_Wheel_joint",  # 左轮关节名称。
    "Right_front_joint",  # 右前腿关节名称。
    "Right_front_child1_joint",  # 右前腿第 1 个子关节名称。
    "Right_front_child2_joint",  # 右前腿第 2 个子关节名称。
    "Right_front_joint3_joint",  # 右前腿第 3 个子关节名称。
    "Right_rear_joint",  # 右后腿关节名称。
    "Right_rear_child1_joint",  # 右后腿子关节名称。
    "Right_Wheel_joint",  # 右轮关节名称。
]

# 轮子刚体，用于接触检测。
COD_WHEEL_BODY_NAMES = [  # 定义轮子刚体名称列表。
    "Left_Wheel_link",  # 左轮刚体名称。
    "Right_Wheel_link",  # 右轮刚体名称。
]

# 不希望频繁撞地的主体/连杆。
COD_UNDESIRED_CONTACT_BODY_NAMES = [  # 定义不希望发生接触的刚体名称列表。
    "base_link",  # 主体刚体名称。
    "Left_front_link",  # 左前腿主连杆名称。
    "Left_front_child1_link",  # 左前腿第 1 个子连杆名称。
    "Left_front_child2_link",  # 左前腿第 2 个子连杆名称。
    "Left_front_child3_link",  # 左前腿第 3 个子连杆名称。
    "Left_rear_link",  # 左后腿主连杆名称。
    "Left_rear_child1_link",  # 左后腿子连杆名称。
    "Right_front_link",  # 右前腿主连杆名称。
    "Right_front_child1_link",  # 右前腿第 1 个子连杆名称。
    "Right_front_child2_link",  # 右前腿第 2 个子连杆名称。
    "Right_front_child3_link",  # 右前腿第 3 个子连杆名称。
    "Right_rear_link",  # 右后腿主连杆名称。
    "Right_rear_child1_link",  # 右后腿子连杆名称。
]

##
# Scene definition
##

COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=None,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        # 原项目 smooth slope 共 10%，内部包含正反坡
        "smooth_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.04),
            platform_width=3.0,
            border_width=0.25,
        ),
        "smooth_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.04),
            platform_width=3.0,
            border_width=0.25,
        ),

        # 近似原项目 rough slope
        # 原项目实际是 slope + random rough 的叠加，内置配置无法直接组合
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.0, 0.05),
            noise_step=0.005,
            downsampled_scale=0.2,
            border_width=0.25,
        ),

        # 原项目楼梯比例：35% / 25%
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.05, 0.07),
            step_width=0.31,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.03, 0.05),
            step_width=0.31,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),

        # 对齐原项目 discrete obstacles，而不是密集砖缝 boxes
        "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.20,
            obstacle_height_mode="choice",
            obstacle_width_range=(1.0, 2.0),
            obstacle_height_range=(0.01, 0.03),
            num_obstacles=20,
            platform_width=3.0,
            border_width=0.25,
        ),
    },
)



@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class RobotSceneCfg(InteractiveSceneCfg):  # 定义交互式训练场景配置。
    """Configuration for the terrain scene with a legged robot."""

    # #平地预训练
    # terrain = TerrainImporterCfg(  # 创建地面地形配置。
    #     prim_path="/World/ground",  # 指定 USD prim 路径。
    #     terrain_type="plane",  # 指定地形类型。
    #     collision_group=-1,  # 设置碰撞组。
    #     physics_material=sim_utils.RigidBodyMaterialCfg(  # 配置物理材质。
    #         friction_combine_mode="multiply",  # 设置摩擦组合方式。
    #         restitution_combine_mode="multiply",  # 设置弹性恢复组合方式。
    #         static_friction=1.0,  # 设置静摩擦系数。
    #         dynamic_friction=1.0,  # 设置动摩擦系数。
    #     ),
    #     visual_material=sim_utils.MdlFileCfg(  # 配置可视化材质。
    #         mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",  # 指定 MDL 材质路径。
    #         project_uvw=True,  # 启用 UVW 投影。
    #         texture_scale=(0.25, 0.25),  # 设置纹理缩放。
    #     ),
    #     debug_vis=False,  # 设置是否显示调试可视化。
    # )

    #复杂地形训练
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=COBBLESTONE_ROAD_CFG,  # None, ROUGH_TERRAINS_CFG
        max_init_terrain_level=0,
        use_terrain_origins = True,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # 机器人会被生成到：
    # /World/envs/env_0/Robot
    # /World/envs/env_1/Robot
    # ...
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # 在每个并行环境中实例化机器人。

    # 接触力传感器。
    # activate_contact_sensors=True 已经在 COD_module.py 的 UsdFileCfg 中启用。
    contact_forces = ContactSensorCfg(  # 创建接触力传感器配置。
        prim_path="{ENV_REGEX_NS}/Robot/.*",  # 指定 USD prim 路径。
        history_length=3,  # 设置传感器历史长度。
        track_air_time=True,  # 设置是否记录离地时间。
    )

    # 灯光。
    sky_light = AssetBaseCfg(  # 创建天空光源资产配置。
        prim_path="/World/skyLight",  # 指定 USD prim 路径。
        spawn=sim_utils.DomeLightCfg(  # 指定资产生成配置。
            intensity=750.0,  # 设置光照强度。
            texture_file=(  # 指定贴图文件。
                f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/"
                "PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"
            ),
        ),
    )


##
# MDP settings
##


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class CommandsCfg:  # 定义策略需要跟踪的外部命令配置。
    """Command specifications for COD balance velocity tracking."""
    base_pos = mdp.UniformPoseCommandCfg(  # 创建底盘位置命令配置。
        asset_name="robot",  # 指定作用的资产名称。
        body_name=BASE_BODY_NAME,
        resampling_time_range=(12.0, 12.0),  # 设置命令重采样时间范围。
        debug_vis=True,  # 设置是否显示调试可视化。
        ranges=mdp.UniformPoseCommandCfg.Ranges(  # 定义命令采样范围。
            pos_x=(0,0),
            pos_y=(0,0),
            pos_z=(0.0, 0.2),  # 设置z轴位置范围。
            roll=(0,0),
            pitch=(0,0),
            yaw=(0,0)
        ),
    )

    base_velocity = mdp.UniformVelocityCommandCfg(  # 创建底盘速度命令配置。
        asset_name="robot",  # 指定作用的资产名称。
        resampling_time_range=(12.0, 12.0),  # 设置命令重采样时间范围。
        rel_standing_envs=0.2,  # 设置站立命令环境比例。
        rel_heading_envs=0.2,  # 设置航向命令环境比例。
        heading_command=True,  # 设置是否使用航向命令。
        heading_control_stiffness=0.2,  # 设置航向控制刚度。
        debug_vis=True,  # 设置是否显示调试可视化。
        ranges=mdp.UniformVelocityCommandCfg.Ranges(  # 定义命令采样范围。
            # 双轮平衡机器人主要跟踪前进速度和 yaw 角速度。
            # 平地训练阶段建议先不训练 y 方向侧移。
            lin_vel_x=(-1.5, 1.5),  # 设置 x 方向线速度范围。
            lin_vel_y=(0.0, 0.0),  # 设置 y 方向线速度范围。
            ang_vel_z=(-1.5, 1.5),  # 设置 yaw 角速度范围。
            heading=(-math.pi, math.pi),  # 设置航向角范围。
        ),
    )


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class ActionsCfg:  # 定义策略输出动作配置。
    """Action specifications for COD robot."""

    # 当前版本：6 个主动关节全部使用位置控制。
    #
    # 6 维动作顺序：
    # 0 Left_front_joint
    # 1 Left_rear_joint
    # 2 Left_Wheel_joint
    # 3 Right_front_joint
    # 4 Right_rear_joint
    # 5 Right_Wheel_joint
    joint_pos = mdp.JointPositionActionCfg(  # 定义腿部关节位置控制动作。
        asset_name="robot",  # 指定作用的资产名称。
        joint_names=COD_LEG_ACTUATED_JOINT_NAMES,  # 指定关节名称。
        scale=0.5,  # 设置动作缩放系数。
        use_default_offset=True,  # 设置是否使用默认偏置。
    )
    wheel_vel = mdp.JointVelocityActionCfg(  # 定义轮子关节速度控制动作。
        asset_name="robot",  # 指定作用的资产名称。
        joint_names=COD_WHEEL_JOINT_NAMES,  # 指定关节名称。
        scale=40.0,  # 降低轮速动作幅度，减少加减速时机体大倾角。
        use_default_offset=True,  # 设置是否使用默认偏置。

    )


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class ObservationsCfg:  # 定义策略观测配置。
    """Observation specifications for COD balance robot."""

    @configclass  # 将下面的类注册为 Isaac Lab 配置类。
    class PolicyCfg(ObsGroup):  # 定义 policy 观测组。
        """Policy observations."""

        # base 状态观测。
        base_lin_vel = ObsTerm(  # 添加底盘线速度观测项。
            func=mdp.base_lin_vel,  # 指定该项调用的函数。
            noise=Unoise(n_min=-0.005, n_max=0.005),  # 设置观测噪声。
        )
        base_ang_vel = ObsTerm(  # 添加底盘角速度观测项。
            func=mdp.base_ang_vel,  # 指定该项调用的函数。
            noise=Unoise(n_min=-0.01, n_max=0.01),  # 设置观测噪声。
        )
        base_pos_z = ObsTerm(  # 添加底盘高度观测项。
            func=mdp.base_pos_z,  # 指定该项调用的函数。
            noise=Unoise(n_min=-0.01, n_max=0.01),  # 设置观测噪声。
        )
        projected_gravity = ObsTerm(  # 添加重力投影观测项。
            func=mdp.projected_gravity,  # 指定该项调用的函数。
            noise=Unoise(n_min=-0.02, n_max=0.02),  # 设置观测噪声。
        )

        # 速度命令。
        velocity_commands = ObsTerm(  # 添加速度命令观测项。
            func=mdp.generated_commands,  # 指定该项调用的函数。
            params={"command_name": "base_velocity"},  # 设置参数字典。
        )
        # 高度命令。
        height_commands = ObsTerm(  # 添加速度命令观测项。
            func=mdp.generated_commands,  # 指定该项调用的函数。
            params={"command_name": "base_pos"},  # 设置参数字典。
        )
        # 关节传感器数据。
        # 读取模型中所有关节的位置和速度，包括主动关节和被动连杆关节。
        joint_pos = ObsTerm(  # 添加关节位置观测项。
            func=mdp.joint_pos_rel,  # 指定该项调用的函数。
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=COD_ALL_JOINT_NAMES)},  # 设置参数字典。
            noise=Unoise(n_min=-0.005, n_max=0.005),  # 设置观测噪声。
        )
        joint_vel = ObsTerm(  # 添加关节速度观测项。
            func=mdp.joint_vel_rel,  # 指定该项调用的函数。
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=COD_ALL_JOINT_NAMES)},  # 设置参数字典。
            noise=Unoise(n_min=-0.3, n_max=0.3),  # 设置观测噪声。
        )

        # 上一步动作。
        actions = ObsTerm(func=mdp.last_action)  # 添加上一时刻动作观测。

        # 平地训练不需要 height_scan。
        # 如果之后切换到粗糙地形，再重新加入 RayCasterCfg 和 mdp.height_scan。

        def __post_init__(self):  # 定义配置初始化后的修正钩子。
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()  # 实例化 policy 观测组配置。


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class EventCfg:  # 定义环境随机化与重置事件配置。
    """Environment randomization and reset events."""

    # 启动时随机化刚体摩擦。
    # 平地训练初期可以先保持范围较窄，等机器人能稳定后再加大随机化。
    physics_material = EventTerm(  # 定义刚体材质随机化事件。
        func=mdp.randomize_rigid_body_material,  # 指定该项调用的函数。
        mode="startup",  # 设置事件触发模式。
        params={  # 设置参数字典。
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.95, 1.05),
            "dynamic_friction_range": (0.9, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    add_base_mass = EventTerm(  # 定义主体质量随机化事件。
        func=mdp.randomize_rigid_body_mass,  # 指定该项调用的函数。
        mode="startup",  # 设置事件触发模式。
        params={  # 设置参数字典。
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY_NAME),
            "mass_distribution_params": (-0.2, 0.2),
            "operation": "add",
        },
    )

    base_com = EventTerm(  # 定义主体质心随机化事件。
        func=mdp.randomize_rigid_body_com,  # 指定该项调用的函数。
        mode="startup",  # 设置事件触发模式。
        params={  # 设置参数字典。
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY_NAME),
            "com_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (-0.2, 0.2),
            },
        },
    )

    base_external_force_torque = EventTerm(  # 定义重置时外力外力矩事件。
        func=mdp.apply_external_force_torque,  # 指定该项调用的函数。
        mode="reset",  # 设置事件触发模式。
        params={  # 设置参数字典。
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY_NAME),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )

    reset_base = EventTerm(  # 定义根状态重置事件。
        func=mdp.reset_root_state_uniform,  # 指定该项调用的函数。
        mode="reset",  # 设置事件触发模式。
        params={  # 设置参数字典。
            # 平地训练时 reset 范围可以比粗糙地形小一点。
            "pose_range": {
                "x": (-0.1, 0.1),
                "y": (-0.05, 0.05),
                "yaw": (-0.5, 0.5),
            },
            "velocity_range": {
                "x": (-0.05, 0.05),
                "y": (-0.02, 0.02),
                "z": (-0.02, 0.02),
                "roll": (-0.02, 0.02),
                "pitch": (-0.02, 0.02),
                "yaw": (-0.05, 0.05),
            },
        },
    )

    reset_robot_joints = EventTerm(  # 定义关节状态重置事件。
        func=mdp.reset_joints_by_scale,  # 指定该项调用的函数。
        mode="reset",  # 设置事件触发模式。
        params={  # 设置参数字典。
            "asset_cfg": SceneEntityCfg("robot", joint_names=COD_ALL_JOINT_NAMES),
            "position_range": (0.98, 1.02),
            "velocity_range": (0.0, 0.0),
        },
    )

    push_robot = EventTerm(  # 定义周期性推扰事件。
        func=mdp.push_by_setting_velocity,  # 指定该项调用的函数。
        mode="interval",  # 设置事件触发模式。
        interval_range_s=(10.0, 15.0),  # 设置事件触发时间间隔。
        params={  # 设置参数字典。
            "velocity_range": {
                "x": (-0.05, 0.05),
                "y": (-0.02, 0.02),
            }
        },
    )

@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class RewardsCfg:  # 定义强化学习奖励项配置。
    """Reward terms for COD balance velocity tracking."""

    # 任务奖励：跟踪前进速度和 yaw 角速度。
    track_lin_vel_xy_exp = RewTerm(  # 定义 xy 平面线速度跟踪奖励。
        func=mdp.track_lin_vel_xy_exp,  # 指定该项调用的函数。
        weight=1.0,  # 设置奖励权重。
        params={  # 设置参数字典。
            "command_name": "base_velocity",
            "std": math.sqrt(0.20),
        },
    )
    # penalty_track_lin_vel_xy_exp = RewTerm(
    #     func=custom_mdp.penalty_tracking_lin_vel_xy_exp,
    #     weight=-0.0,
    #     params={
    #         "command_name": "base_velocity",
    #         "tracking_lin_vel_sigma": 0.05,
    #         "asset_cfg": SceneEntityCfg("robot"),
    #     },
    # )
    track_ang_vel_z_exp = RewTerm(  # 定义 yaw 角速度跟踪奖励。
        func=mdp.track_ang_vel_z_exp,  # 指定该项调用的函数。
        weight=1.0,  # 设置奖励权重。
        params={  # 设置参数字典。
            "command_name": "base_velocity",
            "std": math.sqrt(0.80),
        },
    )

    track_similar_legged_exp = RewTerm(  # 定义左右腿相似性奖励。
        func=custom_mdp.reward_similar_legged,  # 指定该项调用的函数。
        weight=0.8,  # 设置奖励权重。
        params={  # 设置参数字典。
            "tracking_similar_legged_sigma": 0.05,
            # Based on COD_module.py:
            # COD_LEG_ACTUATED_JOINT_NAMES =
            # [Left_front_joint, Left_rear_joint, Right_front_joint, Right_rear_joint].
            # Select the real leg actuator joints explicitly; do not slice a mixed
            # tensor containing wheels/passive joints.
            "left_leg_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Left_front_joint", "Left_rear_joint"],  # 指定关节名称。
            ),
            "right_leg_asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["Right_front_joint", "Right_rear_joint"],  # 指定关节名称。
            ),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # #此处高度跟踪效果不好
    # track_base_height_exp = RewTerm(  # 定义底盘高度跟踪奖励。
    #     func=custom_mdp.track_base_height_exp,  # 指定该项调用的函数。
    #     weight=-0.0,  # 设置奖励权重。
    #     params={  # 设置参数字典。
    #         "command_name": "base_pos",
    #         "std": math.sqrt(0.05),
    #     },
    # )

    # 平衡车重点：限制 z 方向速度、roll/pitch 角速度、姿态倾斜。
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.02)  # 惩罚 z 方向线速度。
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.02)  # 惩罚 roll/pitch 角速度。
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-20.0)  # 惩罚机身姿态倾斜。

    # 电机动作和关节惩罚。
    # - dof_acc_l2: 惩罚关节速度变化过快，抑制高频抖动。
    # - action_rate_l2: 惩罚相邻控制步动作变化过快，抑制电机指令高频变化。
    # dof_vel_l2 = RewTerm(  # 定义关节速度惩罚。
    #     func=mdp.joint_vel_l2,  # 指定该项调用的函数。
    #     weight=-3.0e-3,  # 设置奖励权重。
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=COD_ACTUATED_JOINT_NAMES)},  # 设置参数字典。
    # )
    dof_acc_l2 = RewTerm(  # 定义关节加速度惩罚。
        func=mdp.joint_acc_l2,  # 指定该项调用的函数。
        weight=-1.5e-7,  # 设置奖励权重。
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=COD_ACTUATED_JOINT_NAMES)},  # 设置参数字典。
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.03)  # 惩罚动作变化率。

    # # 关节限位惩罚。
    # dof_pos_limits = RewTerm(
    #     func=mdp.joint_pos_limits,
    #     weight=-1.0,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=COD_ALL_JOINT_NAMES)},
    # )

    # # 不希望 base 和大部分连杆撞地。
    # undesired_contacts = RewTerm(
    #     func=mdp.undesired_contacts,
    #     weight=-1.0,
    #     params={
    #         "sensor_cfg": SceneEntityCfg(
    #             "contact_forces",
    #             body_names=COD_UNDESIRED_CONTACT_BODY_NAMES,
    #         ),
    #         "threshold": 1.0,
    #     },
    # )


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class TerminationsCfg:  # 定义 episode 终止条件配置。
    """Termination terms for COD balance robot on flat ground."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)  # 达到 episode 最大时长时终止。

    # 主体碰撞地面时终止。
    base_contact = DoneTerm(  # 定义主体非法接触终止条件。
        func=mdp.illegal_contact,  # 指定该项调用的函数。
        params={  # 设置参数字典。
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=BASE_BODY_NAME,  # 指定刚体名称。
            ),
            "threshold": 1.0,
        },
    )


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class CurriculumCfg:  # 定义课程学习配置。
    """Curriculum terms for COD balance robot on regular terrain."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)  # 根据速度跟踪表现自动提升/降低地形难度等级。


#
# Environment configuration
#


@configclass  # 将下面的类注册为 Isaac Lab 配置类。
class LocomotionVelocityFlatEnvCfg(ManagerBasedRLEnvCfg):  # 定义平地速度跟踪强化学习环境总配置。
    """COD balance robot velocity-tracking environment on flat ground."""

    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)  # 创建 4096 个并行环境并设置间距。

    observations: ObservationsCfg = ObservationsCfg()  # 绑定观测配置。
    actions: ActionsCfg = ActionsCfg()  # 绑定动作配置。
    commands: CommandsCfg = CommandsCfg()  # 绑定命令配置。

    rewards: RewardsCfg = RewardsCfg()  # 绑定奖励配置。
    terminations: TerminationsCfg = TerminationsCfg()  # 绑定终止条件配置。
    events: EventCfg = EventCfg()  # 绑定事件配置。
    curriculum: CurriculumCfg = CurriculumCfg()  # 绑定课程学习配置。


    def __post_init__(self):  # 定义配置初始化后的修正钩子。
        """Post initialization."""

        # 控制频率 = 1 / (sim.dt * decimation)
        # sim.dt=0.005，decimation=4，因此控制频率为 50 Hz。
        self.decimation = 4
        self.episode_length_s = 20.0

        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # 接触传感器更新周期。
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt

        # 根据是否配置 terrain_levels 课程项，同步地形生成器的 curriculum 开关。
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False
