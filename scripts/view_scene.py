"""Inspect the loaded SO-101 workcell using MuJoCo's passive viewer."""
import argparse
from pathlib import Path
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.sim.controller import Controller, grasp_site
from probing.sim.scene import make_env
from probing.types import Theta, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", default="box")
    args = parser.parse_args()
    env = make_env(args.shape, load_config())
    env.set_theta(Theta(.2, .65, .018, 0., args.shape))
    env.reset(np.random.default_rng(1))
    ctrl = Controller(env)
    ctrl.start(grasp_site(env, env.data.xpos[env.obj]) + [0, 0, .03], 1.45)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [.17, 0., .10]
        viewer.cam.distance = .65
        while viewer.is_running():
            mujoco.mj_step(env.model, env.data, nstep=ctrl.substeps)
            viewer.sync()
            time.sleep(ctrl.dt)


if __name__ == "__main__":
    main()
