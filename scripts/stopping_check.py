"""RQ3: is the task-aware value of information (and so the stopping rule) calibrated?

At every decision point of a task-aware episode (live sim, PF belief), branch the world:
  act now           -> plan, execute the task K times;
  probe q, then act -> run probe q once in sim, update a belief copy, plan, execute K times,
for every available probe q. The K executions use the same task seeds in every branch (common
random numbers), so realized gain(q) = success(q) - success(act now) has low variance.
Compares predicted VOI against realized gain, at stop decisions and at continue decisions.
Usage: scripts/stopping_check.py --out $DATA_ROOT/results/rq3 [--per-shape 200 --k 6]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from probing.belief.particle import ParticleBelief
from probing.library.store import Library
from probing.planner import plan
from probing.selection import Selector
from probing.sim.probes import run_probe
from probing.sim.tasks import run_task
from probing.types import ACT, ROOT, TASKS, Theta, load_config


def initialize(args: argparse.Namespace) -> None:
    global support, truth, cfg, selector, K
    full = Library.load(args.belief_lib)
    truth = Library.load(args.truth_lib)
    support = {str(s): ParticleBelief(full.subset(full.shape == s), robust=True) for s in np.unique(full.shape)}
    cfg = load_config("nominal")
    selector = Selector("task_aware", cfg, args.penalty, args.m)
    K = args.k


def success(belief: ParticleBelief, task: str, obj: Theta, seeds: list[int]) -> tuple[float, float]:
    action, expected = plan(belief, task, belief.lib)
    return float(np.mean([run_task(task, action, obj, np.random.default_rng(s), cfg).success
                          for s in seeds])), expected


def episode(job: tuple[int, str]) -> list[dict]:
    index, task = job
    obj = Theta.from_vec(truth.theta[index], str(truth.shape[index]))
    belief = support[obj.shape].copy()
    rng = np.random.default_rng([903, index, TASKS.index(task)])
    spent, history, out = 0.0, [], []
    while True:
        seeds = [int(s) for s in rng.integers(2**63, size=K)]
        available = selector._available(spent, len(history))
        gains = selector.scores(belief, task, belief.lib, spent, len(history), rng) if available else {}
        net = {p: g - selector.penalty * selector.cost[p] for p, g in gains.items()}
        choice = max(net, key=net.get) if net and max(net.values()) > 1e-12 else ACT
        base, base_expected = success(belief, task, obj, seeds)
        realized, branch_beliefs = {}, {}
        for q in available:
            b = belief.copy()
            b.update(q, run_probe(q, obj, np.random.default_rng(rng.integers(2**63)), cfg, noise=True))
            realized[q], _ = success(b, task, obj, seeds)
            realized[q] -= base
            branch_beliefs[q] = b
        out.append(dict(index=int(index), shape=obj.shape, task=task, step=len(history), history=list(history),
                        spent=spent, choice=choice, predicted=gains, realized=realized,
                        cost={q: selector.cost[q] for q in available}, act_success=base,
                        act_expected=base_expected))
        if choice == ACT:
            return out
        belief = branch_beliefs[choice]
        history.append(choice)
        spent += selector.cost[choice]


def run_batched(jobs: list[tuple[int, str]], backend: str, f) -> None:
    """Same branching protocol, all live episodes in lock-step, simulator calls batched by (primitive, shape).

    Identical (theta, action, seed) requests share one trajectory, so every branch keeps the
    common random numbers of the scalar version."""
    from collections import defaultdict
    from probing.batched_backend import get_backend
    sim = get_backend(backend)
    live = []
    for index, task in jobs:
        obj = Theta.from_vec(truth.theta[index], str(truth.shape[index]))
        live.append(dict(index=int(index), task=task, obj=obj, belief=support[obj.shape].copy(),
                         rng=np.random.default_rng([903, index, TASKS.index(task)]),
                         spent=0.0, history=[]))
    while live:
        probes = defaultdict(list)
        for e in live:
            rng = e["rng"]
            e["seeds"] = [int(s) for s in rng.integers(2**63, size=K)]
            e["available"] = selector._available(e["spent"], len(e["history"]))
            e["gains"] = (selector.scores(e["belief"], e["task"], e["belief"].lib, e["spent"],
                                          len(e["history"]), rng) if e["available"] else {})
            net = {p: g - selector.penalty * selector.cost[p] for p, g in e["gains"].items()}
            e["choice"] = max(net, key=net.get) if net and max(net.values()) > 1e-12 else ACT
            e["base"] = plan(e["belief"], e["task"], e["belief"].lib)
            for q in e["available"]:
                probes[q, e["obj"].shape].append((e, q, int(rng.integers(2**63))))
        for (q, shape), group in probes.items():
            results = sim.run_probes(q, shape, np.array([e["obj"].vec() for e, _, _ in group]),
                                     np.array([s for _, _, s in group], dtype=np.uint64), cfg)
            for (e, _, _), result in zip(group, results, strict=True):
                b = e["belief"].copy()
                b.update(q, result)
                e.setdefault("branches", {})[q] = (b, plan(b, e["task"], b.lib)[0])
        tasks = defaultdict(list)
        for e in live:
            arms = {None: e["base"][0], **{q: a for q, (_, a) in e.get("branches", {}).items()}}
            for arm, action in arms.items():
                for s in e["seeds"]:
                    tasks[e["task"], e["obj"].shape].append((e, arm, action, s))
        outcomes = defaultdict(list)
        for (task, shape), group in tasks.items():
            results = sim.run_tasks(task, shape, np.array([e["obj"].vec() for e, *_ in group]),
                                    np.array([a for _, _, a, _ in group]),
                                    np.array([s for *_, s in group], dtype=np.uint64), cfg)
            for (e, arm, _, _), result in zip(group, results, strict=True):
                outcomes[id(e), arm].append(result.success)
        survivors = []
        for e in live:
            base = float(np.mean(outcomes[id(e), None]))
            realized = {q: float(np.mean(outcomes[id(e), q])) - base for q in e["available"]}
            f.write(json.dumps(dict(index=e["index"], shape=e["obj"].shape, task=e["task"],
                                    step=len(e["history"]), history=list(e["history"]), spent=e["spent"],
                                    choice=e["choice"], predicted=e["gains"], realized=realized,
                                    cost={q: selector.cost[q] for q in e["available"]},
                                    act_success=base, act_expected=e["base"][1])) + "\n")
            if e["choice"] != ACT:
                e["belief"] = e["branches"][e["choice"]][0]
                e["history"].append(e["choice"])
                e["spent"] += selector.cost[e["choice"]]
                survivors.append(e)
            e.pop("branches", None)
        live = survivors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--belief-lib", default=str(ROOT / "results/libraries/train.npz"))
    ap.add_argument("--truth-lib", default=str(ROOT / "results/libraries/test.npz"))
    ap.add_argument("--per-shape", type=int, default=200)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--penalty", type=float, default=0.08)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=("cpu", "gpu", "warp_cpu", "reference"), default="cpu",
                    help="cpu: scalar simulator in a process pool; otherwise lock-step batched calls")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth_shapes = Library.load(args.truth_lib).shape
    picks = [i for s in np.unique(truth_shapes) for i in np.flatnonzero(truth_shapes == s)[:args.per_shape]]
    jobs = [(i, t) for i in picks for t in TASKS]
    path = args.out / f"decisions_lambda{args.penalty}.jsonl"
    if args.backend != "cpu":
        initialize(args)
        with open(path, "w") as f:
            run_batched(jobs, args.backend, f)
        print(path)
        return
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args,)) as pool, open(path, "w") as f:
        for recs in pool.map(episode, jobs, chunksize=4):
            for r in recs:
                f.write(json.dumps(r) + "\n")
    print(path)


if __name__ == "__main__":
    main()
