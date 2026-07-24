# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard teleoperation script for an RSL-RL checkpoint.

Controls:
    W / S: forward / backward velocity command
    A / D: left / right yaw-rate command
    E: manually reset robot state
    Q or Esc: quit
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Keyboard-control an RL agent checkpoint with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during playback.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--real-time", action="store_true", default=True, help="Run in real-time, if possible.")
parser.add_argument("--lin_vel", type=float, default=0.6, help="Forward/backward command speed in m/s.")
parser.add_argument("--yaw_vel", type=float, default=0.8, help="Left/right yaw-rate command in rad/s.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata
import os
import time

import carb
import gymnasium as gym
import omni
import omni.appwindow
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_tasks  # noqa: F401
import test_0.tasks  # noqa: F401


installed_version = metadata.version("rsl-rl-lib")


class KeyboardCommand:
    """Stores keyboard command states from the Isaac Sim viewport."""

    def __init__(self):
        self.forward = 0.0
        self.yaw = 0.0
        self._manual_reset_requested = False
        self.should_quit = False
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._subscription = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_keyboard_event)

    def close(self):
        if self._subscription is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._subscription)
            self._subscription = None

    def _on_keyboard_event(self, event):
        pressed = event.type in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_REPEAT)
        released = event.type == carb.input.KeyboardEventType.KEY_RELEASE
        key = event.input

        if key == carb.input.KeyboardInput.UP:
            self.forward = 2.5 if pressed else 0.0 if released and self.forward > 0.0 else self.forward
        elif key == carb.input.KeyboardInput.DOWN:
            self.forward = -2.5 if pressed else 0.0 if released and self.forward < 0.0 else self.forward
        elif key == carb.input.KeyboardInput.LEFT:
            self.yaw = 2 if pressed else 0.0 if released and self.yaw > 0.0 else self.yaw
        elif key == carb.input.KeyboardInput.RIGHT:
            self.yaw = -2 if pressed else 0.0 if released and self.yaw < 0.0 else self.yaw
        elif event.type == carb.input.KeyboardEventType.KEY_PRESS and key == carb.input.KeyboardInput.E:
            self._manual_reset_requested = True
        elif pressed and key in (carb.input.KeyboardInput.Q, carb.input.KeyboardInput.ESCAPE):
            self.should_quit = True
        return True

    def consume_manual_reset(self) -> bool:
        should_reset = self._manual_reset_requested
        self._manual_reset_requested = False
        return should_reset

    def as_tensor(self, device: torch.device, num_envs: int, lin_vel: float, yaw_vel: float) -> torch.Tensor:
        command = torch.zeros(num_envs, 3, device=device)
        command[:, 0] = self.forward * lin_vel
        command[:, 2] = self.yaw * yaw_vel
        return command


def _get_command_term(env, command_name: str):
    command_manager = env.unwrapped.command_manager
    if hasattr(command_manager, "get_term"):
        return command_manager.get_term(command_name)
    if hasattr(command_manager, "_terms") and command_name in command_manager._terms:
        return command_manager._terms[command_name]
    raise AttributeError(f"Could not access command term '{command_name}' from the command manager.")


def _write_velocity_command(env, command_name: str, command: torch.Tensor):
    term = _get_command_term(env, command_name)
    if hasattr(term, "cfg") and hasattr(term.cfg, "heading_command"):
        term.cfg.heading_command = False
    if hasattr(term, "vel_command_b"):
        term.vel_command_b[:, : command.shape[1]] = command
    if hasattr(term, "_command"):
        term._command[:, : command.shape[1]] = command
    if hasattr(term, "command") and isinstance(term.command, torch.Tensor):
        term.command[:, : command.shape[1]] = command


def _disable_automatic_resets(env):
    termination_manager = getattr(env.unwrapped, "termination_manager", None)
    if termination_manager is None:
        carb.log_warn("Automatic reset suppression is only implemented for ManagerBasedRLEnv environments.")
        return

    def compute_without_reset():
        termination_manager._truncated_buf[:] = False
        termination_manager._terminated_buf[:] = False
        if hasattr(termination_manager, "_term_dones"):
            termination_manager._term_dones[:] = False
        return termination_manager.dones

    termination_manager.compute = compute_without_reset


def _reset_policy_state(policy, runner, dones: torch.Tensor):
    if version.parse(installed_version) >= version.parse("4.0.0"):
        policy.reset(dones)
    else:
        actor_critic = getattr(runner.alg, "actor_critic", None)
        if actor_critic is not None:
            actor_critic.reset(dones)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Run keyboard teleoperation through a trained RSL-RL policy."""
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "keyboard_play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during keyboard playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    _disable_automatic_resets(env)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    keyboard = KeyboardCommand()
    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    timestep = 0

    print("[INFO] Keyboard control is ready: W/S forward/backward, A/D turn, E reset, Q or Esc quit.")
    try:
        while simulation_app.is_running() and not keyboard.should_quit:
            start_time = time.time()
            command = keyboard.as_tensor(env.unwrapped.device, env.num_envs, args_cli.lin_vel, args_cli.yaw_vel)
            _write_velocity_command(env, "base_velocity", command)
            if keyboard.consume_manual_reset():
                print("[INFO] Manual reset triggered by E key.")
                obs, _ = env.reset()
                _write_velocity_command(env, "base_velocity", command)
                reset_dones = torch.ones(env.num_envs, dtype=torch.bool, device=env.unwrapped.device)
                _reset_policy_state(policy, runner, reset_dones)
            obs = env.get_observations()
            with torch.inference_mode():
                actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            _write_velocity_command(env, "base_velocity", command)
            _reset_policy_state(policy, runner, dones)
            if args_cli.video:
                timestep += 1
                if timestep == args_cli.video_length:
                    break
            else:
                timestep += 1

            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        keyboard.close()
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()