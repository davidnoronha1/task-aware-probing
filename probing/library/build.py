"""Offline simulator builder. Simulator modules are imported only by build calls."""
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version

import numpy as np

from probing import batched_backend as sim
from probing.library.store import Library, metadata
from probing.types import PROBES, TASKS, Theta


def _row(job: tuple) -> tuple:
    obj, cfg, counts, seed, repeats, task_repeats = job
    rng = np.random.default_rng(seed)
    feat, variance = {}, {}
    for p in PROBES:
        # Likelihood mean = mean of noisy readings: noise-free readings are biased
        # by up to ~1 sd relative to the noisy mean (sensor quantisation, pose noise).
        samples = np.array([sim.scalar_probe(p, obj, rng, cfg, noise=True).features for _ in range(repeats)])
        feat[p] = samples.mean(axis=0)
        variance[p] = samples.var(axis=0, ddof=1)
    # Success probability over task_repeats noisy executions (reset/pose noise).
    success = {t: [np.mean([sim.scalar_task(t, i, obj, rng, cfg).success for _ in range(task_repeats)])
                   for i in range(counts[t])] for t in TASKS}
    return feat, variance, success


def _batched_rows(objects, seeds, counts, cfg, repeats, task_repeats, backend, batch_size):
    """Enumerate world rows in object/action/repeat order within each shape."""
    theta = np.stack([obj.vec() for obj in objects])
    shapes = np.array([obj.shape for obj in objects])
    streams = [np.random.default_rng(seed) for seed in seeds]
    rows = [({}, {}, {}) for obj in objects]
    for shape in np.unique(shapes):
        members = np.flatnonzero(shapes == shape)
        for name in (*PROBES, *TASKS):
            probe = name in PROBES
            width = repeats if probe else counts[name] * task_repeats
            samples = None
            for start in range(0, len(members) * width, batch_size):
                slots = np.arange(start, min(start + batch_size, len(members) * width))
                indices = members[slots // width]
                if backend == "reference":
                    batch_seeds = seeds[indices]
                    row_streams = [streams[i] for i in indices]
                else:
                    batch_seeds = np.array([streams[i].bit_generator.random_raw() for i in indices],
                                           dtype=np.uint64)
                    row_streams = None
                simulator = sim.get_backend(backend, streams=row_streams)
                if probe:
                    readings = simulator.run_probes(name, str(shape), theta[indices], batch_seeds,
                                                    cfg, noise=True)
                    values = np.stack([r.features for r in readings])
                else:
                    actions = slots % width // task_repeats
                    results = simulator.run_tasks(name, str(shape), theta[indices], actions,
                                                  batch_seeds, cfg)
                    values = np.array([r.success for r in results])
                if len(values) != len(slots):
                    raise ValueError("Backend returned an unexpected number of results")
                if samples is None:
                    samples = np.empty((len(members) * width, *values.shape[1:]), dtype=values.dtype)
                samples[start:start + len(slots)] = values
            for i, readings in zip(members, samples.reshape(len(members), width, -1)):
                feat, variance, success = rows[i]
                if probe:
                    feat[name] = readings.mean(axis=0)
                    variance[name] = readings.var(axis=0, ddof=1)
                else:
                    success[name] = readings.reshape(counts[name], task_repeats).mean(axis=1)
    return rows


def build(objects: list[Theta], cfg: dict, rng: np.random.Generator, workers: int = 1,
          n_noise_repeats: int = 8, task_repeats: int = 2, *, backend: str = "cpu",
          batch_size: int = 4096) -> Library:
    """Per object: feature mean over n_noise_repeats noisy probe runs, success probability
    over task_repeats noisy executions. Sigma = sqrt of within-object variance pooled over objects."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if not objects or n_noise_repeats < 2 or task_repeats < 1 or workers < 1:
        raise ValueError("Need objects, a positive worker count and at least two noise repeats")
    actions = {t: sim.action_table(t, cfg) for t in TASKS}
    counts = {t: len(a) for t, a in actions.items()}
    seeds = rng.integers(2**63, size=len(objects)).astype(np.uint64)
    jobs = [(o, cfg, counts, seed, n_noise_repeats, task_repeats) for o, seed in zip(objects, seeds)]
    if backend != "cpu":
        rows = _batched_rows(objects, seeds, counts, cfg, n_noise_repeats, task_repeats,
                             backend, batch_size)
    elif workers == 1:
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
