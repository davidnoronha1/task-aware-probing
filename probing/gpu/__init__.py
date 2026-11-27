"""Shape-homogeneous batches of SO-101 probe and task rollouts."""
from copy import deepcopy
import os

import numpy as np

from probing.sim.tasks import action_table
from probing.types import PROBES, ProbeResult, TaskResult
from . import reference

# Bound physics, CUDA graph scratch, and the control-clock sensor buffers.
_MAX_WORLDS = int(os.environ.get("PROBING_GPU_MAX_WORLDS", 4096))


def _inputs(thetas, seeds, backend):
    if backend not in ("gpu", "warp_cpu", "reference"):
        raise ValueError(f"Unknown backend {backend!r}")
    thetas, seeds = np.asarray(thetas), np.asarray(seeds)
    if thetas.ndim != 2 or thetas.shape[1] != 4 or seeds.shape != (len(thetas),):
        raise ValueError("Expected thetas (n, 4) and seeds (n,)")
    return thetas, seeds


def _rollouts(backend, thetas, seeds, run, actions=None):
    """Coalesce exact CUDA requests and expand independent result objects.

    Floating point contact reductions on CUDA can resolve in different orders.
    Give repeated requests in a batch the very same sampled trajectory.
    """
    if not len(thetas):
        return []
    from .batch_env import device_scope
    rows = []
    inverse = []
    if backend == "gpu":
        seen = {}
        for i, (theta, seed) in enumerate(zip(thetas, seeds)):
            key = (*theta, int(seed), None if actions is None else int(actions[i]))
            if key not in seen:
                seen[key] = len(rows)
                rows.append(i)
            inverse.append(seen[key])
    else:
        rows = range(len(thetas))
    results = []
    with device_scope(backend):
        for start in range(0, len(rows), _MAX_WORLDS):
            results.extend(run(rows[start:start+_MAX_WORLDS]))
    if len(rows) == len(thetas):
        return results
    return [deepcopy(results[j]) for j in inverse]


def _fallback(results, rerun):
    """Replace diverged (None) GPU rows with CPU-reference rollouts of the same request."""
    from .batch_env import EPA_STATS
    bad = [i for i, r in enumerate(results) if r is None]
    if bad:
        EPA_STATS["nonfinite_fallback"] = EPA_STATS.get("nonfinite_fallback", 0) + len(bad)
        for i, r in zip(bad, rerun(np.array(bad))):
            results[i] = r
    return results


def run_probes(probe: str, shape: str, thetas: np.ndarray, seeds: np.ndarray,
               cfg: dict, noise: bool = True, backend: str = "gpu") -> list[ProbeResult]:
    """Run the same probe on each object, preserving the supplied order."""
    thetas, seeds = _inputs(thetas, seeds, backend)
    if probe not in PROBES:
        raise KeyError(probe)
    if backend == "reference":
        return reference.probes(probe, shape, thetas, seeds, cfg, noise)
    from .probes import probes
    results = _rollouts(backend, thetas, seeds,
                        lambda rows: probes(probe, shape, thetas[rows], seeds[rows], cfg, noise))
    return _fallback(results, lambda rows: reference.probes(probe, shape, thetas[rows], seeds[rows], cfg, noise))


def run_tasks(task: str, shape: str, thetas: np.ndarray, action_indices: np.ndarray,
              seeds: np.ndarray, cfg: dict, backend: str = "gpu") -> list[TaskResult]:
    """Run one action per object, grouping compatible trajectories internally."""
    thetas, seeds = _inputs(thetas, seeds, backend)
    indices = np.asarray(action_indices)
    if indices.shape != seeds.shape or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("Expected integer action_indices (n,)")
    if ((indices < 0) | (indices >= len(action_table(task, cfg)))).any():
        raise IndexError("Action index outside task action table")
    if backend == "reference":
        return reference.tasks(task, shape, thetas, indices, seeds, cfg)
    from .tasks import tasks
    results = _rollouts(backend, thetas, seeds,
                        lambda rows: tasks(task, shape, thetas[rows], indices[rows], seeds[rows], cfg),
                        actions=indices)
    return _fallback(results, lambda rows: reference.tasks(task, shape, thetas[rows], indices[rows],
                                                           seeds[rows], cfg))
