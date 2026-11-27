"""Evaluate paired probe policies using distinct belief and truth libraries."""
import argparse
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

from probing.library.store import Library
from probing.selection import SELECTORS
from probing.types import ROOT, TASKS, load_config
from probing.batched_episode import Episode, run_many
from scripts import run_ladder as ladder


def resolve(job: tuple) -> Episode:
    seed, episode, index, task, policy = job
    shape = str(ladder.truth.shape[index])
    key = shape if shape in ladder.support else None
    return Episode(ladder.selectors[policy], task, ladder.support[key], ladder.truth, index,
                   (801, seed, episode, TASKS.index(task)),
                   None if ladder.belief is None else ladder.belief[key])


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
    parser.add_argument("--backend", choices=("reference", "gpu", "warp_cpu"), default="gpu")
    parser.add_argument("--wave-size", type=int, default=8192,
                        help="Episodes advanced in lock-step; larger waves give larger GPU batches")
    args = parser.parse_args()
    if args.belief == "gru" and args.observe != "sim":
        parser.error("GRU requires --observe sim for raw sequences")
    if args.gru_histories and not (args.robust and args.belief == "gru"):
        parser.error("--gru-histories requires --robust --belief gru")
    pairs = ladder.policies(args)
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

        def expanded_jobs():
            for job in jobs:
                for policy in range(len(pairs)):
                    yield (*job, policy)

        records = run_many(expanded_jobs(), load_config(args.world), workers=args.workers,
                           backend=args.backend, wave_size=args.wave_size, observe=args.observe, execute=args.execute,
                           initializer=ladder.initialize, initargs=(args, pairs, replay_path),
                           resolve=resolve)
        with (out / "episodes.jsonl").open("w") as log:
            for (seed, episode, _, _, policy), rec in zip(expanded_jobs(), records, strict=True):
                rec.update(seed=seed, episode=episode, penalty=pairs[policy][1])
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
