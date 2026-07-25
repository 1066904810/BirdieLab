#!/usr/bin/env python3

"""Open Isaac Sim and load the COD robot in a standalone scene."""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Open Isaac Sim and import the COD robot.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of robot instances.")
parser.add_argument("--dt", type=float, default=0.005, help="Physics time-step in seconds.")
parser.add_argument("--robot_height", type=float, default=0.4, help="Initial robot height in meters.")
parser.add_argument("--env_spacing", type=float, default=2.5, help="Spacing between environments.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext

from cod_kinematic_debug_cfg import CODRobotSceneCfg


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=args_cli.dt, device=args_cli.device))
    sim.set_camera_view(eye=(1.8, 1.8, 1.2), target=(0.0, 0.0, 0.3))

    scene_cfg = CODRobotSceneCfg(num_envs=args_cli.num_envs, env_spacing=args_cli.env_spacing)
    scene_cfg.robot.init_state.pos = (0.0, 0.0, args_cli.robot_height)
    scene = InteractiveScene(scene_cfg)

    sim.reset()

    physics_dt = sim.get_physics_dt()
    while simulation_app.is_running():
        scene.write_data_to_sim()
        sim.step()
        scene.update(physics_dt)


if __name__ == "__main__":
    main()
    simulation_app.close()