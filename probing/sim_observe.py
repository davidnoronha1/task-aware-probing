"""Simulator adapters for paired library-based decision episodes."""
from collections.abc import Callable
from time import perf_counter

import numpy as np

from probing import episode
from probing.library.store import Library
from probing.selection import Selector
from probing.sim.probes import run_probe
from probing.sim.tasks import action_table, run_task
from probing.types import ProbeResult, TaskResult, Theta


def make_observer(cfg: dict) -> Callable[[str, Theta, np.random.Generator], ProbeResult]:
    """Capture the execution world's noise and dynamics in an episode callback."""
    def observe(probe: str, theta: Theta, rng: np.random.Generator) -> ProbeResult:
        return run_probe(probe, theta, rng, cfg, noise=True)
    return observe


def execute_task(task: str, action: int, theta: Theta, rng: np.random.Generator,
                 cfg: dict) -> TaskResult:
    return run_task(task, action, theta, rng, cfg)


def run_sim_episode(selector: Selector, task: str, lib: Library, truth: Library,
                    true_index: int, rng: np.random.Generator, cfg: dict, *,
                    observe: str = "sim", execute: str = "sim", belief=None) -> dict:
    """Reuse the canonical policy loop and optionally measure its chosen action live."""
    if observe not in ("sim", "library") or execute not in ("sim", "library"):
        raise ValueError("Unknown observation or execution mode")
    if execute == "sim" and not np.array_equal(action_table(task, cfg), lib.actions[task]):
        raise ValueError(f"Simulator and belief action tables differ for {task}")
    start = perf_counter()
    task_rng = np.random.default_rng(rng.integers(2**63))
    observer = make_observer(cfg) if observe == "sim" else None
    rec = episode.run(selector, task, lib, truth, true_index, rng, observer, belief)
    if execute == "sim":
        obj = Theta.from_vec(rec["theta"], rec["shape"])
        result = execute_task(task, rec["action"], obj, task_rng, cfg)
        rec.update(success=bool(result.success), margin=float(result.margin),
                   library_success_probability=rec["true_success_probability"],
                   true_success_probability=None)
    rec.update(observe=observe, execute=execute, episode_seconds=perf_counter()-start)
    return rec
