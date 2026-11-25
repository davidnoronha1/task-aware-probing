"""Offline simulator builder. Simulator modules are imported only by build calls."""
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

import numpy as np

from probing.library.store import Library, metadata
from probing.types import PROBES, TASKS, Theta


def _row(job: tuple) -> tuple:
    from probing.sim.probes import run_probe
    from probing.sim.tasks import run_task

    obj, cfg, counts, seed, repeats = job
    rng = np.random.default_rng(seed)
    feat, variance = {}, {}
    for p in PROBES:
        feat[p] = run_probe(p, obj, rng, cfg, noise=False).features
        if repeats:
            samples = [run_probe(p, obj, rng, cfg, noise=True).features for _ in range(repeats)]
            variance[p] = np.var(samples, axis=0, ddof=1)
    success = {t: [run_task(t, i, obj, rng, cfg).success for i in range(counts[t])] for t in TASKS}
    return feat, variance, success


def build(objects: list[Theta], cfg: dict, rng: np.random.Generator, workers: int = 1,
          n_noise_repeats: int = 8, noise_subset: int = 32) -> Library:
    """Pool within-object sample variances on a random subset to estimate sensor sigma."""
    from probing.sim.tasks import action_table

    if not objects or n_noise_repeats < 2 or noise_subset < 1 or workers < 1:
        raise ValueError("Need objects, positive worker/subset sizes and at least two repeats")
    actions = {t: action_table(t, cfg) for t in TASKS}
    counts = {t: len(a) for t, a in actions.items()}
    chosen = set(rng.choice(len(objects), min(noise_subset, len(objects)), replace=False))
    jobs = [(o, cfg, counts, rng.integers(2**63), n_noise_repeats if i in chosen else 0)
            for i, o in enumerate(objects)]
    if workers == 1:
        rows = list(map(_row, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_row, jobs))
    feat = {p: np.stack([f[p] for f, _, _ in rows]) for p in PROBES}
    sigma = {p: np.sqrt(np.mean([v[p] for _, v, _ in rows if v], axis=0)) for p in PROBES}
    success = {t: np.stack([s[t] for _, _, s in rows]) for t in TASKS}
    return Library(np.stack([o.vec() for o in objects]), [o.shape for o in objects], feat,
                   sigma, success, actions, metadata(cfg, version("mujoco"), n_noise_repeats))
