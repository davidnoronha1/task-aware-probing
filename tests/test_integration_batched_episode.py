"""Evaluate a decision policy against an explicit, separate ground-truth library."""
from collections.abc import Callable
from time import perf_counter

import numpy as np

from probing.belief.particle import ParticleBelief
from probing.library.store import Library
from probing.planner import plan, oracle
from probing.selection import Selector
from probing.types import ACT, SEQ_CHANNELS, SEQ_LEN, ProbeResult, Theta


def frozen_run(selector: Selector, task: str, lib: Library, truth: Library, true_index: int,
        rng: np.random.Generator, observe: Callable[[str, Theta, np.random.Generator], ProbeResult] | None = None,
        belief: ParticleBelief | None = None) -> dict:
    """Run one episode. An injected belief is copied. Library observations are feature-only."""
    if not np.array_equal(lib.actions[task], truth.actions[task]):
        raise ValueError("Belief and truth action tables differ")
    belief = ParticleBelief(lib) if belief is None else belief.copy()
    obj = Theta.from_vec(truth.theta[true_index], str(truth.shape[true_index]))
    # Couple execution and per-probe noise across policies with the same episode seed.
    streams = [np.random.default_rng(seed) for seed in rng.integers(2**63, size=len(selector.cost) + 1)]
    policy_rng, *sensors = streams
    sensor = dict(zip(selector.cost, sensors))
    outcome = float(rng.random())
    probes, costs, seconds = [], [], []
    entropy = [belief.entropy()]
    spent = 0.
    while True:
        start = perf_counter()
        p = selector.choose(belief, task, lib, spent, len(probes), policy_rng)
        seconds.append(perf_counter() - start)
        if p == ACT:
            break
        if observe is None:
            features = sensor[p].normal(truth.feat[p][true_index], truth.sigma[p])
            result = ProbeResult(p, features, np.full((SEQ_LEN, SEQ_CHANNELS), np.nan),
                                 selector.cost[p], {"sequence_available": False})
        else:
            result = observe(p, obj, sensor[p])
        belief.update(p, result)
        probes.append(p)
        costs.append(float(result.cost))
        spent += costs[-1]
        entropy.append(belief.entropy())
    action, expected = (oracle(true_index, task, truth) if selector.name == "oracle"
                        else plan(belief, task, lib))
    probability = float(truth.success[task][true_index, action])
    diagnostics = {"rejected_observations": belief.rejected} if getattr(belief, "robust", False) else {}
    return dict(**diagnostics, selector=selector.name, task=task, true_index=int(true_index), theta=obj.vec().tolist(),
                shape=obj.shape, probes=probes, costs=costs, total_cost=spent, entropy=entropy,
                action=action, expected_success=expected, true_success_probability=probability,
                success=bool(outcome < probability), decision_seconds=seconds)


def test_frozen_episode(monkeypatch):
    from probing import episode
    from probing.library.synthetic import generate

    monkeypatch.setattr(episode, "perf_counter", lambda: 0.)
    monkeypatch.setitem(globals(), "perf_counter", lambda: 0.)
    lib = generate(12, np.random.default_rng(1))
    truth = generate(4, np.random.default_rng(2))
    selector = Selector("random")
    for seed in range(5):
        a, b = (np.random.default_rng(seed) for _ in range(2))
        args = (selector, "lift_place", lib, truth, 1)
        assert frozen_run(*args, a) == episode.run(*args, b)
        assert a.bit_generator.state == b.bit_generator.state


class RepeatPush(Selector):
    def choose(self, belief, task, lib, spent_cost, n_probes, rng):
        return "centre_push" if n_probes < 2 else ACT


def test_reference_lockstep(monkeypatch):
    from probing import batched_backend as backend
    from probing.batched_episode import Episode, run_many
    from probing.library.synthetic import generate
    from probing.sim_observe import run_sim_episode
    from probing.types import load_config

    cfg = load_config()
    lib = generate(6, np.random.default_rng(101))
    truth = generate(2, np.random.default_rng(102))
    truth.shape[1] = "bottle"
    task = "push_to_target"
    rng = np.random.default_rng(103)
    for table in (lib, truth):
        table.actions[task] = backend.action_table(task, cfg)
        table.success[task] = rng.random((len(table.theta), len(table.actions[task])))
        table.feat["centre_push"] = rng.normal(0., .1, (len(table.theta), 3))
        table.sigma["centre_push"] = np.full(3, .2)
    specs = [Episode(s, task, lib, truth, i, 5+i)
             for i in (0, 1, 0) for s in (Selector("none"), RepeatPush("random"))]
    calls = []
    def track(func):
        def wrapped(name, shape, thetas, *args, **kwargs):
            calls.append((name, shape, len(thetas)))
            return func(name, shape, thetas, *args, **kwargs)
        return wrapped
    get_backend = backend.get_backend
    def tracked_backend(name, **kwargs):
        original = get_backend(name, **kwargs)
        return backend.Backend(track(original.run_probes), track(original.run_tasks))
    monkeypatch.setattr(backend, "get_backend", tracked_backend)
    for mode in ("sim", "library"):
        records = list(run_many(specs, cfg, observe=mode, execute=mode, workers=2))
        for spec, rec in zip(specs, records, strict=True):
            expected = run_sim_episode(spec.selector, task, lib, truth, spec.index,
                                       np.random.default_rng(spec.seed), cfg, observe=mode, execute=mode)
            for timing in ("decision_seconds", "episode_seconds"):
                del rec[timing], expected[timing]
            assert rec == expected
    assert sorted(calls) == sorted([("centre_push", "box", 2), ("centre_push", "bottle", 1)] * 2
                                   + [(task, "box", 4), (task, "bottle", 2)])
