"""Measure paired live feature shifts in units of the nominal training noise."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from probing.library.store import Library
from probing.sim.probes import run_probe
from probing.types import PROBES, Theta, load_config


def measure(train: Library, truth: Library, world: str, n: int) -> list[dict]:
    """Replay both worlds from common per-object and per-probe sensor seeds."""
    nominal, shifted = load_config(), load_config(world)
    order = np.random.default_rng([802, 0]).permutation(len(truth.shape))[:n]
    rows = []
    for shape in np.unique(truth.shape[order]):
        mask = train.shape == shape
        lib = train.subset(mask) if mask.any() else train
        for index in order[truth.shape[order] == shape]:
            theta = Theta.from_vec(truth.theta[index], str(shape))
            for j, probe in enumerate(PROBES):
                seed = [901, int(index), j]
                y, z = [run_probe(probe, theta, np.random.default_rng(seed), cfg).features
                        for cfg in (nominal, shifted)]
                sigma = np.maximum(lib.sigma[probe], 1e-12)
                distance = np.linalg.norm((z - lib.feat[probe]) / sigma, axis=1).min()
                rows.append(dict(index=int(index), shape=shape, probe=probe,
                                 max_shift_sigma=np.max(np.abs(z-y) / sigma),
                                 nearest_support_distance=distance))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--world", default="reality_gap_030")
    parser.add_argument("--objects", type=int, default=60)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train, truth = Library.load(args.train), Library.load(args.truth)
    if not 1 <= args.objects <= len(truth.theta):
        parser.error("Invalid object count")
    rows = measure(train, truth, args.world, args.objects)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
