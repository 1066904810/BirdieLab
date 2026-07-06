# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)

def reward_projected_gravity(
    env: ManagerBasedRLEnv,
    tracking_gravity_sigma: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward keeping the base upright, matching the Genesis exponential form.

    Genesis reference:
        projected_gravity_error = square(1 + projected_gravity[:, 2])
        reward = exp(-projected_gravity_error / tracking_gravity_sigma)
    """
    asset: Articulation = env.scene[asset_cfg.name]
    projected_gravity_error = torch.square(1.0 + asset.data.projected_gravity_b[:, 2])
    return torch.exp(-projected_gravity_error / tracking_gravity_sigma)

def reward_similar_legged(
    env: ManagerBasedRLEnv,
    tracking_similar_legged_sigma: float,
    left_leg_asset_cfg: SceneEntityCfg,
    right_leg_asset_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward left/right leg actuator joint similarity.

    The joint selection must come from the real actuator joints defined in
    ``COD_module.py``:

    - left leg motors: ``Left_front_joint``, ``Left_rear_joint``
    - right leg motors: ``Right_front_joint``, ``Right_rear_joint``

    This function intentionally does not slice a mixed joint tensor such as
    ``0:2`` or ``3:5``.  The caller provides the left and right actuator joints
    explicitly, so passive joints and wheel joints are not accidentally included.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    left_leg_pos = asset.data.joint_pos[:, left_leg_asset_cfg.joint_ids]
    right_leg_pos = asset.data.joint_pos[:, right_leg_asset_cfg.joint_ids]
    legged_error = torch.sum(torch.square(left_leg_pos + right_leg_pos), dim=1)
    return torch.exp(-legged_error / tracking_similar_legged_sigma)


def penalty_tracking_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    tracking_lin_vel_sigma: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential penalty for not tracking the target linear velocity command.

    This term is zero when the base linear velocity matches the commanded x/y
    velocity, and smoothly increases toward 1.0 as the tracking error grows:

        penalty = 1 - exp(-lin_vel_error / tracking_lin_vel_sigma)

    Use a negative RewardTerm weight to make it a penalty in the total reward.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(torch.square(command[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return 1.0 - torch.exp(-lin_vel_error / tracking_lin_vel_sigma)


def track_base_height_exp(
    env: ManagerBasedRLEnv,
    target_height_range: tuple[float, float],
    tracking_height_sigma: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking a randomized target base/root height.

    Genesis reference:
        base_height_error = square(base_pos[:, 2] - commands[:, 3])
        reward = exp(-base_height_error / tracking_height_sigma)

    In this Isaac Lab environment the height command is not part of
    ``base_velocity``, so a per-environment target height is sampled from
    ``target_height_range`` and reused during the run.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    target_heights = getattr(env, "_target_base_heights", None)
    if target_heights is None or target_heights.shape[0] != env.num_envs:
        min_height, max_height = target_height_range
        target_heights = torch.empty(env.num_envs, device=env.device).uniform_(min_height, max_height)
        setattr(env, "_target_base_heights", target_heights)
    height_error = torch.square(asset.data.root_pos_w[:, 2] - target_heights)
    return torch.exp(-height_error / tracking_height_sigma)
