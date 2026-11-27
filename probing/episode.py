"""Evaluate a decision policy against an explicit, separate ground-truth library."""
from collections.abc import Callable, Generator
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from probing.belief.particle import ParticleBelief
from probing.library.store import Library
from probing.planner import plan, oracle
from probing.selection import Selector
from probing.types import ACT, SEQ_CHANNELS, SEQ_LEN, ProbeResult, Theta


@dataclass
class ProbeRequest:
    probe: str
    obj: Theta
    rng: np.random.Generator
    seed: int


def steps(selector: Selector, task: str, lib: Library, truth: Library, true_index: int,
          rng: np.random.Generator, belief: ParticleBelief | None = None
          ) -> Generator[ProbeRequest, ProbeResult, dict]:
    """Yield each observation request and return the completed decision record."""
    if not np.array_equal(lib.actions[task], truth.actions[task]):
        raise ValueError("Belief and truth action tables differ")
    belief = ParticleBelief(lib) if belief is None else belief.copy()
    obj = Theta.from_vec(truth.theta[true_index], str(truth.shape[true_index]))
    # Couple execution and per-probe noise across policies with the same episode seed.
    policy_seed, *sensor_seeds = rng.integers(2**63, size=len(selector.cost) + 1)
    policy_rng = np.random.default_rng(policy_seed)
    sensor = {p: np.random.default_rng(s) for p, s in zip(selector.cost, sensor_seeds)}
    seeds = dict(zip(selector.cost, map(int, sensor_seeds)))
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
        # First use shares the original scalar seed. A seed-only simulator
        # gets a stable independent substream for subsequent uses of this probe.
        visit = probes.count(p)
        seed = seeds[p] if not visit else int(np.random.SeedSequence(
            [seeds[p], visit]).generate_state(1, dtype=np.uint64)[0])
        result = yield ProbeRequest(p, obj, sensor[p], seed)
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


def library_reading(request: ProbeRequest, truth: Library, index: int, cost: float) -> ProbeResult:
    p = request.probe
    features = request.rng.normal(truth.feat[p][index], truth.sigma[p])
    return ProbeResult(p, features, np.full((SEQ_LEN, SEQ_CHANNELS), np.nan),
                       cost, {"sequence_available": False})


def run(selector: Selector, task: str, lib: Library, truth: Library, true_index: int,
        rng: np.random.Generator, observe: Callable[[str, Theta, np.random.Generator], ProbeResult] | None = None,
        belief: ParticleBelief | None = None) -> dict:
    """Run one episode. An injected belief is copied. Library observations are feature-only."""
    policy = steps(selector, task, lib, truth, true_index, rng, belief)
    result = None
    while True:
        try:
            request = policy.send(result)
        except StopIteration as done:
            return done.value
        result = (library_reading(request, truth, true_index, selector.cost[request.probe])
                  if observe is None else observe(request.probe, request.obj, request.rng))
