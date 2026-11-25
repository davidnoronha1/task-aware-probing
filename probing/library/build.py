"""Offline simulator builder. Simulator modules are imported only by build calls."""
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

import numpy as np

from probing.library.store import Library, metadata
from probing.types import PROBES, TASKS, Theta


def _row(job: tuple) -> tuple:
    from probing.sim.probes import run_probe
    from probing.sim.tasks import run_task

    obj, cfg, counts, seed, repeats, task_repeats = job
    rng = np.random.default_rng(seed)
    feat, variance = {}, {}
    for p in PROBES:
        # Likelihood mean = mean of noisy readings: noise-free readings are biased
        # by up to ~1 sd relative to the noisy mean (sensor quantisation, pose noise).
        samples = np.array([run_probe(p, obj, rng, cfg, noise=True).features for _ in range(repeats)])
        feat[p] = samples.mean(axis=0)
        variance[p] = samples.var(axis=0, ddof=1)
    # Success probability over task_repeats noisy executions (reset/pose noise).
    success = {t: [np.mean([run_task(t, i, obj, rng, cfg).success for _ in range(task_repeats)])
                   for i in range(counts[t])] for t in TASKS}
    return feat, variance, success


def build(objects: list[Theta], cfg: dict, rng: np.random.Generator, workers: int = 1,
          n_noise_repeats: int = 8, task_repeats: int = 2) -> Library:
    """Per object: feature mean over n_noise_repeats noisy probe runs, success probability
    over task_repeats noisy executions. Sigma = sqrt of within-object variance pooled over objects."""
    from probing.sim.tasks import action_table

    if not objects or n_noise_repeats < 2 or task_repeats < 1 or workers < 1:
        raise ValueError("Need objects, a positive worker count and at least two noise repeats")
    actions = {t: action_table(t, cfg) for t in TASKS}
    counts = {t: len(a) for t, a in actions.items()}
    jobs = [(o, cfg, counts, rng.integers(2**63), n_noise_repeats, task_repeats) for o in objects]
    if workers == 1:
        rows = list(map(_row, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_row, jobs, chunksize=4))
    feat = {p: np.stack([f[p] for f, _, _ in rows]) for p in PROBES}
    sigma = {p: np.sqrt(np.mean([v[p] for _, v, _ in rows], axis=0)) for p in PROBES}
    success = {t: np.stack([s[t] for _, _, s in rows]) for t in TASKS}
    var = {p: np.stack([v[p] for _, v, _ in rows]) for p in PROBES}
    return Library(np.stack([o.vec() for o in objects]), [o.shape for o in objects], feat,
                   sigma, success, actions, metadata(cfg, version("mujoco"), n_noise_repeats), var)
