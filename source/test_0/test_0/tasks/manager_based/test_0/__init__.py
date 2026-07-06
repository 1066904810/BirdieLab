# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    # COD 双轮平衡机器人速度跟踪训练环境
    id="COD-Balance-Velocity-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        # 对应 test_0_env_cfg.py 中的环境配置类：
        # class LocomotionVelocityRoughEnvCfg(ManagerBasedRLEnvCfg)
        "env_cfg_entry_point": f"{__name__}.test_0_env_cfg:LocomotionVelocityFlatEnvCfg",
        # 对应 agents/rsl_rl_ppo_cfg.py 中的 PPO 配置类
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
