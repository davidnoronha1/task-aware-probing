import time

import mujoco as mj
import numpy as np
import pytest

from probing.sim.controller import Controller, grasp_site, prepare_grasp
from probing.sim.scene import Env, make_env, scene_xml
from probing.types import Theta, load_config


@pytest.mark.parametrize("shape", ["box", "bottle", "tall_box"])
def test_recompiled_dynamics(shape):
    cfg = load_config()
    theta = Theta(.31, .49, .021, -.009, shape)
    e = make_env(shape, cfg)
    assert make_env(shape, cfg).model is e.model
    e.set_theta(theta)
    rebuilt = Env(mj.MjModel.from_xml_string(scene_xml(e.spec, e.sim, theta)), e.spec, e.sim, shape)
    for world in (e, rebuilt):
        world.reset(np.random.default_rng(32))
        world.data.qpos[8] += .014
        world.data.qvel[6:] = [.14, -.08, -.1, .7, -.3, .2]
        mj.mj_forward(world.model, world.data)
        mj.mj_step(world.model, world.data, nstep=200)
    np.testing.assert_allclose(e.data.qpos, rebuilt.data.qpos, rtol=0, atol=1e-6)


def test_loaded_grasp_and_throughput():
    e = make_env("box", load_config())
    e.set_theta(Theta(.2, .6, .012, -.004))
    e.reset(np.random.default_rng(0), False)
    c = Controller(e)
    site = grasp_site(e, e.data.xpos[e.obj])
    prepare_grasp(c, site, 2.5)
    c.move(.4, site + [0, 0, .03])
    c.move(.5)
    assert .025 < e.data.xpos[e.obj, 2] - e.size[2] < .034
    start = time.perf_counter()
    mj.mj_step(e.model, e.data, nstep=5000)
    print(f"Loaded SO-101 throughput {5000/(time.perf_counter()-start):,.0f} steps/s")
    assert e.data.xpos[e.obj, 2] - e.size[2] > .024
