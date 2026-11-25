"""Recompute one probe's stored features and noise estimate in an existing library.

Use after changing a probe in probing/sim/probes.py when task action tables are unchanged,
which avoids a full library rebuild. Same estimator as probing.library.build: the stored
feature is the mean of n noisy runs, and sigma is the within-object std pooled over objects.
"""
import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probing.library.store import Library
from probing.types import Theta, load_config


def _row(job):
    from probing.sim.probes import run_probe
    probe, vec, shape, cfg, seed, repeats = job
    rng = np.random.default_rng(seed)
    obj = Theta.from_vec(vec, shape)
    samples = np.array([run_probe(probe, obj, rng, cfg, noise=True).features for _ in range(repeats)])
    return samples.mean(0), samples.var(0, ddof=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("libraries", nargs="+", type=Path)
    ap.add_argument("--probe", nargs="+", required=True)
    ap.add_argument("--config", default="nominal")
    ap.add_argument("--n-noise-repeats", type=int, default=6)
    ap.add_argument("--workers", type=int, default=22)
    ap.add_argument("--seed", type=int, default=4242)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for path in args.libraries:
      lib = Library.load(path)
      if lib.var is None:
          lib.var = {p: np.full_like(f, np.nan) for p, f in lib.feat.items()}
      for probe in args.probe:
        start = perf_counter()
        rng = np.random.default_rng([args.seed, zlib.crc32(f"{path.name}/{probe}".encode())])
        jobs = [(probe, v, str(s), cfg, int(rng.integers(2**63)), args.n_noise_repeats)
                for v, s in zip(lib.theta, lib.shape)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(_row, jobs, chunksize=8))
        lib.feat[probe] = np.stack([m for m, _ in rows])
        lib.var[probe] = np.stack([v for _, v in rows])
        lib.sigma[probe] = np.sqrt(lib.var[probe].mean(axis=0))
        refreshed = json.loads(lib.meta.get("refreshed", "{}"))
        refreshed[probe] = dict(seed=args.seed, n_noise_repeats=args.n_noise_repeats)
        lib.meta = dict(lib.meta, refreshed=json.dumps(refreshed))
        print(f"{path}: refreshed {probe} for {len(jobs)} objects in {perf_counter()-start:.1f} s; "
              f"pooled sigma={np.round(lib.sigma[probe], 4)}")
      if np.isnan(np.concatenate([v.ravel() for v in lib.var.values()])).any():
          lib.var = None  # some probes were not refreshed: per-object variances incomplete
      lib.save(path)


if __name__ == "__main__":
    main()
