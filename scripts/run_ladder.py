"""Evaluate paired probe policies using distinct belief and truth libraries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from tempfile import NamedTemporaryFile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from probing.belief.particle import ParticleBelief
from probing.library.store import Library
from probing.selection import SELECTORS, Selector
from probing.sim_observe import run_sim_episode
from probing.types import ROOT, TASKS, load_config


def policies(args: argparse.Namespace) -> list[tuple[str, float]]:
    """Resolve baseline, task-aware and information-gain sweep defaults and overrides."""
    overrides = {}
    for spec in args.lambdas:
        name, values = spec.split("=", 1)
        if name not in args.selectors or name in overrides:
            raise ValueError(f"Invalid selector override {name}")
        overrides[name] = [float(x) for x in values.split(",")]
    pairs = []
    for name in args.selectors:
        defaults = (args.info_penalties if name == "info_gain" else args.penalties
                    if name.startswith("task_aware") else [0.])
        pairs.extend((name, p) for p in overrides.get(name, defaults))
    if len(set(pairs)) != len(pairs) or any(p < 0 or not np.isfinite(p) for _, p in pairs):
        raise ValueError("Penalties must be finite, nonnegative and unique per selector")
    return pairs


def initialize(args: argparse.Namespace, pairs: list[tuple[str, float]], replay_path: str | None = None) -> None:
    """Load static tables and the optional CPU checkpoint once per process."""
    global support, truth, world, selectors, belief, modes
    full = Library.load(args.belief_lib)
    truth = Library.load(args.truth_lib)
    # Shape is visible, so the belief only covers training objects of the same shape.
    # Unseen shapes (held-out) fall back to the support of all training shapes.
    support = {str(s): full.subset(full.shape == s) for s in np.unique(full.shape)}
    support[None] = full
    world = load_config(args.world)
    cfg = load_config(full.meta.get("config", "nominal"))
    selectors = [Selector(name, cfg, p, args.m, args.inner_m,
                          distinct_probes=args.robust and args.belief == "gru"
                          and (replay_path is None or name == "task_aware2")) for name, p in pairs]
    belief = None
    if args.belief == "gru":
        import torch
        from probing.belief.gru_ensemble import GRUBelief, GRUEnsemble
        from probing.belief.robust import CanonicalGRUBelief, ReplayGRUBelief
        torch.set_num_threads(1)
        ensemble = GRUEnsemble.load(args.checkpoint, device="cpu")
        if replay_path is not None:
            bank = np.load(replay_path, mmap_mode="r")
            belief = {k: ReplayGRUBelief(lib, ensemble, bank if k is None else bank[full.shape == k])
                      for k, lib in support.items()}
        else:
            belief_class = CanonicalGRUBelief if args.robust else GRUBelief
            belief = {k: belief_class(lib, ensemble) for k, lib in support.items()}
    elif args.robust:
        belief = {k: ParticleBelief(lib, robust=True) for k, lib in support.items()}
    modes = dict(observe=args.observe, execute=args.execute)


def paired(job: tuple) -> list[dict]:
    seed, episode, index, task = job
    records = []
    shape = str(truth.shape[index])
    key = shape if shape in support else None
    lib = support[key]
    prior = None if belief is None else belief[key]
    for selector in selectors:
        rng = np.random.default_rng([801, seed, episode, TASKS.index(task)])
        rec = run_sim_episode(selector, task, lib, truth, index, rng, world, belief=prior, **modes)
        rec.update(seed=seed, episode=episode, penalty=selector.penalty)
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--belief-lib", type=Path, required=True)
    parser.add_argument("--truth-lib", type=Path, required=True)
    parser.add_argument("--belief", choices=("pf", "gru"), default="pf")
    parser.add_argument("--robust", action="store_true",
                        help="Screen PF readings. For GRUs, use training replay when supplied, otherwise use distinct probes and canonical input order.")
    parser.add_argument("--gru-histories", type=Path,
                        help="Nominal training histories for native task_aware/info_gain replay. Two-step search uses the feature model.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results/gru/ensemble.pt")
    parser.add_argument("--observe", choices=("library", "sim"), default="sim")
    parser.add_argument("--execute", choices=("library", "sim"), default="library")
    parser.add_argument("--world", default="nominal")
    parser.add_argument("--selectors", nargs="+", choices=SELECTORS, default=SELECTORS)
    parser.add_argument("--penalties", type=float, nargs="+", default=[.03, .12, .30])
    parser.add_argument("--info-penalties", type=float, nargs="+", default=[.3, 1.2, 3.])
    parser.add_argument("--lambdas", nargs="+", default=[], metavar="SELECTOR=L1,L2")
    parser.add_argument("--episodes", type=int, help="Truth objects per seed and task (default all)")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seeds", type=int, default=1, help="Number of seeds starting at zero")
    seeds.add_argument("--seed-values", type=int, nargs="+", help="Explicit seed values")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--m", type=int, default=12)
    parser.add_argument("--inner-m", type=int, default=4)
    parser.add_argument("--output", "--out", type=Path, default=ROOT / "results/ladder")
    args = parser.parse_args()
    if args.belief == "gru" and args.observe != "sim":
        parser.error("GRU requires --observe sim for raw sequences")
    if args.gru_histories and not (args.robust and args.belief == "gru"):
        parser.error("--gru-histories requires --robust --belief gru")
    pairs = policies(args)
    seeds = args.seed_values or list(range(args.seeds))
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds) or args.workers < 1:
        parser.error("Need distinct nonnegative seeds and positive worker count")
    with np.load(args.truth_lib) as truth_file:
        n = len(truth_file["theta"])
    episodes = n if args.episodes is None else args.episodes
    if not 1 <= episodes <= n:
        parser.error(f"--episodes must be between 1 and {n} (sampling without replacement per seed)")
    jobs = []
    for seed in seeds:
        order = np.random.default_rng([802, seed]).permutation(n)[:episodes]
        jobs.extend((seed, j, int(i), task) for j, i in enumerate(order) for task in TASKS)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ExitStack() as stack:
        replay_path = None
        if args.gru_histories:
            from probing.belief.robust import sequence_bank
            replay = stack.enter_context(NamedTemporaryFile(suffix=".npy"))
            np.save(replay, sequence_bank(Library.load(args.belief_lib), args.gru_histories))
            replay.flush()
            replay_path = replay.name
        pool = stack.enter_context(ProcessPoolExecutor(args.workers, initializer=initialize,
                                                       initargs=(args, pairs, replay_path)))
        with (out / "episodes.jsonl").open("w") as log:
            for records in pool.map(paired, jobs):
                for rec in records:
                    print(json.dumps(rec, allow_nan=False), file=log)
    elapsed = perf_counter()-start
    count = len(jobs)*len(pairs)
    from scripts.report_ladder import summarize_log
    summarize_log(out / "episodes.jsonl", out)
    manifest = dict(args=vars(args), seeds=seeds, policies=pairs, episodes=count, ladder_seconds=elapsed)
    (out / "run.json").write_text(json.dumps(manifest, default=str, indent=2) + "\n")
    print(f"{count} episodes in {elapsed:.2f} s ({elapsed/count:.4f} wall seconds/episode)")


if __name__ == "__main__":
    main()
