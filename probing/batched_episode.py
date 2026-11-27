"""Drive persistent chunks of CPU policies against a single parent-owned simulator."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from probing import batched_backend as sim, episode
from probing.library.store import Library
from probing.selection import Selector


@dataclass
class Episode:
    selector: Selector
    task: str
    lib: Library
    truth: Library
    index: int
    seed: int | tuple[int, ...]
    belief: object = None


def _start(chunk, resolve, cfg, observe, execute):
    """Install one wave in this dedicated policy worker."""
    global _active
    _active = {}
    checked = set()
    for i, item in chunk:
        spec = resolve(item) if resolve else item
        key = (spec.task, id(spec.lib))
        if execute == "sim" and key not in checked:
            if not np.array_equal(sim.action_table(spec.task, cfg), spec.lib.actions[spec.task]):
                raise ValueError(f"Simulator and belief action tables differ for {spec.task}")
            checked.add(key)
        rng = np.random.default_rng(spec.seed)
        task_seed = int(rng.integers(2**63))
        gen = episode.steps(spec.selector, spec.task, spec.lib, spec.truth, spec.index, rng, spec.belief)
        _active[i] = (gen, spec, task_seed, perf_counter())
    return _advance(dict.fromkeys(_active), observe)


def _advance(replies, observe):
    requests, finished = [], []
    for i, result in replies.items():
        gen, spec, task_seed, start = _active[i]
        while True:
            try:
                request = gen.send(result)
            except StopIteration as done:
                finished.append((i, done.value, task_seed, start))
                del _active[i]
                break
            if observe == "sim":
                requests.append((i, request.probe, request.obj, request.seed))
                break
            result = episode.library_reading(request, spec.truth, spec.index,
                                             spec.selector.cost[request.probe])
    return requests, finished


def _wave(pools, items, cfg, observe, execute, backend, resolve):
    indexed = list(enumerate(items))
    size = (len(items) + len(pools) - 1) // len(pools)
    chunks = [indexed[start:start + size] for start in range(0, len(items), size)]
    pending = [pool.submit(_start, chunk, resolve, cfg, observe, execute)
               for pool, chunk in zip(pools, chunks) if chunk]
    streams, records, starts = {}, {}, {}
    tasks = defaultdict(list)
    while pending:
        probes = defaultdict(list)
        replies = [dict() for _ in pools]
        for future in pending:
            requests, finished = future.result()
            for i, probe, obj, seed in requests:
                probes[probe, obj.shape].append((i, obj.vec(), seed))
            for i, rec, seed, start in finished:
                records[i] = rec
                starts[i] = start
                rec.update(observe=observe, execute=execute, episode_seconds=perf_counter()-start)
                if execute == "sim":
                    tasks[rec["task"], rec["shape"]].append((i, rec["theta"], rec["action"], seed))
        for (probe, shape), group in probes.items():
            ids, theta, seeds = zip(*group)
            sensors = None
            if backend == "reference":
                sensors = []
                for i, seed in zip(ids, seeds):
                    key = (i, probe)
                    if key not in streams:
                        streams[key] = np.random.default_rng(seed)
                    sensors.append(streams[key])
            simulator = sim.get_backend(backend, streams=sensors)
            results = simulator.run_probes(probe, shape, np.array(theta),
                                           np.array(seeds, dtype=np.uint64), cfg)
            for i, result in zip(ids, results, strict=True):
                replies[i // size][i] = result
        pending = [pool.submit(_advance, reply, observe)
                   for pool, reply in zip(pools, replies) if reply]

    for (task, shape), group in tasks.items():
        ids, theta, actions, seeds = zip(*group)
        results = sim.run_tasks(task, shape, np.array(theta), np.array(actions),
                                np.array(seeds, dtype=np.uint64), cfg, backend=backend)
        for i, result in zip(ids, results, strict=True):
            rec = records[i]
            rec.update(success=bool(result.success), margin=float(result.margin),
                       library_success_probability=rec["true_success_probability"],
                       true_success_probability=None, episode_seconds=perf_counter()-starts[i])
    return [records[i] for i in range(len(items))]


def run_many(episodes, cfg: dict, *, observe: str = "sim", execute: str = "sim",
             backend: str = "reference", workers: int = 1, wave_size: int = 8192,
             initializer=None, initargs=(), resolve=None):
    """Yield input-ordered records. Optionally resolve compact jobs to Episodes in workers.

    Each single-process executor owns its suspended generators across rounds. Spawn
    keeps workers independent of any CUDA context initialized in the parent.
    """
    if min(workers, wave_size) < 1 or {observe, execute} - {"sim", "library"}:
        raise ValueError("Invalid workers, wave size or observation/execution mode")
    if backend not in ("reference", "gpu", "warp_cpu"):
        raise ValueError(f"Unknown backend {backend!r}")
    iterator = iter(episodes)
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(
            1, mp_context=get_context("spawn"), initializer=initializer, initargs=initargs))
            for _ in range(min(workers, wave_size))]
        while items := list(islice(iterator, wave_size)):
            yield from _wave(pools, items, cfg, observe, execute, backend, resolve)
