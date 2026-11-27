"""Build an independently seeded simulator library for one evaluation split."""
import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from probing.library.build import build
from probing.types import ROOT, THETA_NAMES, Theta, load_config

# heldout_train: belief support built on the fly for a new, visible shape (disjoint seed from heldout truth).
SPLIT_SEEDS = {"train": 6101, "val": 6102, "test": 6103, "heldout": 6104, "heldout_train": 6105}


def sample_objects(cfg: dict, split: str, shapes: list[str] | None, n: int,
                   scale: float, rng: np.random.Generator) -> list[Theta]:
    """Sample uniform priors, expanding held-out intervals around their midpoints."""
    specs = cfg["heldout_shapes" if split.startswith("heldout") else "shapes"]
    shapes = list(specs) if shapes is None else shapes
    if not shapes or len(set(shapes)) != len(shapes) or set(shapes) - specs.keys():
        raise ValueError(f"Choose distinct {split} shapes from {list(specs)}")
    if n < 1 or not np.isfinite(scale) or scale < 1 or (scale != 1 and split != "heldout"):
        raise ValueError("Need positive n and range-scale >= 1 (widening only for heldout)")
    bounds = np.array([cfg["prior"][key] for key in THETA_NAMES])
    mid = bounds.mean(axis=1)
    width = (bounds[:, 1] - bounds[:, 0]) * scale / 2
    objects = []
    for shape in shapes:
        low = mid - width
        low[0] = max(low[0], specs[shape]["shell_mass"])
        low[1] = max(low[1], np.finfo(float).eps)
        objects.extend(Theta.from_vec(row, shape) for row in rng.uniform(low, mid + width, (n, len(mid))))
    return objects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+")
    parser.add_argument("--n", type=int, required=True, help="Objects per shape")
    parser.add_argument("--split", choices=SPLIT_SEEDS, required=True)
    parser.add_argument("--range-scale", type=float, default=1.)
    parser.add_argument("--config", default="nominal")
    parser.add_argument("--backend", choices=("cpu", "reference", "gpu", "warp_cpu"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n-noise-repeats", type=int, default=8)
    parser.add_argument("--task-repeats", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "results/libraries" / f"{args.config}_{args.split}.npz"
    cfg = load_config(args.config)
    seed = SPLIT_SEEDS[args.split]
    rng = np.random.default_rng(seed)
    objects = sample_objects(cfg, args.split, args.shapes, args.n, args.range_scale, rng)
    start = perf_counter()
    lib = build(objects, cfg, rng, args.workers, args.n_noise_repeats, args.task_repeats,
                backend=args.backend, batch_size=args.batch_size)
    if args.backend != "cpu":
        lib.meta["backend"] = args.backend
    if args.backend in ("gpu", "warp_cpu"):
        from probing.gpu.batch_env import EPA_STATS
        lib.meta["epa_horizon_overflow"] = dict(EPA_STATS)
        print(f"GPU numerics: {EPA_STATS}")
    lib.meta.update(split=args.split, seed=seed, range_scale=args.range_scale,
                    config=args.config, task_repeats=args.task_repeats)
    out.parent.mkdir(parents=True, exist_ok=True)
    lib.save(out)
    print(f"Saved {len(objects)} objects to {out} in {perf_counter()-start:.2f} s")


if __name__ == "__main__":
    main()
