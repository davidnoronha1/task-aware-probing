"""Evaluate a decision policy against an explicit, separate ground-truth library."""
from collections.abc import Callable
from time import perf_counter

import numpy as np

from probing.belief.particle import ParticleBelief
from probing.library.store import Library
from probing.planner import plan, oracle
from probing.selection import Selector
from probing.types import ACT, SEQ_CHANNELS, SEQ_LEN, ProbeResult, Theta


def run(selector: Selector, task: str, lib: Library, truth: Library, true_index: int,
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
