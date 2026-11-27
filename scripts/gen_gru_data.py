"""Record random noisy simulator histories in the GRU trainer's NPZ format."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from probing.library.store import Library
from probing.sim_observe import make_observer
from probing.types import PROBES, ROOT, SEQ_CHANNELS, SEQ_LEN, Theta, load_config


def _history(obj: Theta, seed: np.random.SeedSequence, cfg: dict) -> tuple:
    rng = np.random.default_rng(seed)
    length = rng.integers(5)
    ids = np.full(4, -1, dtype=np.int64)
    seq = np.zeros((4, SEQ_LEN, SEQ_CHANNELS), dtype=np.float32)
    ids[:length] = rng.integers(len(PROBES), size=length)
    observe = make_observer(cfg)
    for i in range(length):
        seq[i] = observe(PROBES[ids[i]], obj, rng).seq
    return ids, seq


def generate(lib: Library, cfg: dict, n: int, seed: int, workers: int) -> dict:
    """Seed each history independently of process scheduling."""
    if min(n, workers) < 1:
        raise ValueError("Need positive history and worker counts")
    if lib.meta.get("split", "train") != "train":
        raise ValueError("Use the training library to generate GRU training histories")
    draw, noise = np.random.SeedSequence(seed).spawn(2)
    rows = np.random.default_rng(draw).integers(len(lib.theta), size=n)
    jobs = ((Theta.from_vec(lib.theta[i], str(lib.shape[i])) for i in rows), noise.spawn(n), repeat(cfg))
    probes = np.empty((n, 4), dtype=np.int64)
    seq = np.empty((n, 4, SEQ_LEN, SEQ_CHANNELS), dtype=np.float32)
    with ProcessPoolExecutor(workers) as pool:
        for i, (probes_i, seq_i) in enumerate(pool.map(_history, *jobs, chunksize=4)):
            probes[i], seq[i] = probes_i, seq_i
    return dict(theta=lib.theta[rows], probes=probes, seq=seq)


def generate_batched(lib: Library, cfg: dict, n: int, seed: int, backend: str) -> dict:
    """Same history distribution, with every (probe, shape) group run as one batched call."""
    from probing.batched_backend import get_backend

    if n < 1:
        raise ValueError("Need a positive history count")
    if lib.meta.get("split", "train") != "train":
        raise ValueError("Use the training library to generate GRU training histories")
    draw, noise = np.random.SeedSequence(seed).spawn(2)
    rows = np.random.default_rng(draw).integers(len(lib.theta), size=n)
    probes = np.full((n, 4), -1, dtype=np.int64)
    seeds = np.empty((n, 4), dtype=np.uint64)
    for i, child in enumerate(noise.spawn(n)):
        rng = np.random.default_rng(child)
        length = rng.integers(5)
        probes[i, :length] = rng.integers(len(PROBES), size=length)
        seeds[i] = rng.integers(2**63, size=4, dtype=np.uint64)
    seq = np.zeros((n, 4, SEQ_LEN, SEQ_CHANNELS), dtype=np.float32)
    sim = get_backend(backend)
    shapes = lib.shape[rows]
    for p, probe in enumerate(PROBES):
        for shape in np.unique(shapes):
            hist, step = np.nonzero((probes == p) & (shapes == shape)[:, None])
            if not len(hist):
                continue
            results = sim.run_probes(probe, str(shape), lib.theta[rows[hist]], seeds[hist, step], cfg)
            seq[hist, step] = np.stack([r.seq for r in results])
    return dict(theta=lib.theta[rows], probes=probes, seq=seq)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", "--train-lib", type=Path, required=True)
    parser.add_argument("--n", "--samples", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", default="nominal")
    parser.add_argument("--seed", type=int, default=7101)
    parser.add_argument("--backend", choices=("cpu", "gpu", "warp_cpu", "reference"), default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "results/gru/histories.npz")
    args = parser.parse_args()
    lib, cfg = Library.load(args.library), load_config(args.config)
    data = (generate(lib, cfg, args.n, args.seed, args.workers) if args.backend == "cpu"
            else generate_batched(lib, cfg, args.n, args.seed, args.backend))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    print(f"Saved {args.n} histories to {args.out}")
    if args.backend in ("gpu", "warp_cpu"):
        from probing.gpu.batch_env import EPA_STATS
        print(f"GPU numerics: {EPA_STATS}")


if __name__ == "__main__":
    main()
