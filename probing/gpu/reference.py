"""Single-world CPU oracle for the batched interface."""
import numpy as np

from probing.sim.probes import run_probe
from probing.sim.tasks import run_task
from probing.types import Theta


def probes(probe, shape, thetas, seeds, cfg, noise):
    return [run_probe(probe, Theta.from_vec(row, shape), np.random.default_rng(int(seed)), cfg, noise)
            for row, seed in zip(thetas, seeds)]


def tasks(task, shape, thetas, actions, seeds, cfg):
    return [run_task(task, int(action), Theta.from_vec(row, shape), np.random.default_rng(int(seed)), cfg)
            for row, action, seed in zip(thetas, actions, seeds)]
