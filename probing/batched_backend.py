"""Simulator boundary for batched callers and legacy CPU streams."""
from collections.abc import Callable
from functools import partial
from importlib import import_module
from typing import NamedTuple

import numpy as np

from probing.types import Theta, ProbeResult, TaskResult


class Backend(NamedTuple):
    run_probes: Callable
    run_tasks: Callable


def get_backend(name: str, *, streams: list[np.random.Generator] | None = None) -> Backend:
    """Bind a device or resume row-aligned CPU streams for legacy scalar parity."""
    if name == "reference":
        return Backend(partial(_reference_probes, streams=streams), partial(_reference_tasks, streams=streams))
    if streams is not None:
        raise ValueError("Continuing CPU streams requires the reference backend")
    if name in ("gpu", "warp_cpu"):
        module = import_module("probing.gpu")
        return Backend(partial(module.run_probes, backend=name), partial(module.run_tasks, backend=name))
    raise ValueError(f"Unknown backend {name!r}")


def action_table(task: str, cfg: dict) -> np.ndarray:
    from probing.sim.tasks import action_table as table
    return table(task, cfg)


def scalar_probe(probe: str, obj: Theta, rng: np.random.Generator, cfg: dict,
                 noise: bool = True) -> ProbeResult:
    from probing.sim.probes import run_probe
    return run_probe(probe, obj, rng, cfg, noise=noise)


def scalar_task(task: str, action: int, obj: Theta, rng: np.random.Generator,
                cfg: dict) -> TaskResult:
    from probing.sim.tasks import run_task
    return run_task(task, action, obj, rng, cfg)


def _rng(row: int, seed: int, streams) -> np.random.Generator:
    # Scalar evaluation historically continues streams across rollouts. The
    # default frozen API has independent, freshly seeded rows on every call.
    return np.random.default_rng(int(seed)) if streams is None else streams[row]


def _reference_probes(probe, shape, thetas, seeds, cfg, noise=True, *, streams):
    return [scalar_probe(probe, Theta.from_vec(theta, shape), _rng(i, seed, streams), cfg, noise)
            for i, (theta, seed) in enumerate(zip(thetas, seeds, strict=True))]


def _reference_tasks(task, shape, thetas, action_indices, seeds, cfg, *, streams):
    return [scalar_task(task, int(action), Theta.from_vec(theta, shape), _rng(i, seed, streams), cfg)
            for i, (theta, action, seed) in enumerate(zip(thetas, action_indices, seeds, strict=True))]


def run_probes(probe: str, shape: str, thetas: np.ndarray, seeds: np.ndarray,
               cfg: dict, noise: bool = True, backend: str = "gpu") -> list[ProbeResult]:
    """Run a shape-homogeneous probe batch with one fresh stream per seed."""
    return get_backend(backend).run_probes(probe, shape, thetas, seeds, cfg, noise=noise)


def run_tasks(task: str, shape: str, thetas: np.ndarray, action_indices: np.ndarray,
              seeds: np.ndarray, cfg: dict, backend: str = "gpu") -> list[TaskResult]:
    """Run actions in row order with one fresh stream per seed."""
    return get_backend(backend).run_tasks(task, shape, thetas, action_indices, seeds, cfg)
