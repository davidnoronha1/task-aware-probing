"""Concatenate libraries with identical action tables (e.g. train + on-the-fly held-out shapes)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from probing.library.store import Library
from probing.types import PROBES, TASKS


def merge(libs: list[Library]) -> Library:
    """Stack rows. Sigma is re-pooled from per-object variances (required)."""
    first = libs[0]
    if any(lib.var is None for lib in libs):
        raise ValueError("Merging needs per-object variances")
    for lib in libs[1:]:
        if any(not np.array_equal(lib.actions[t], first.actions[t]) for t in TASKS):
            raise ValueError("Action tables differ")
    cat = lambda key, names: {k: np.concatenate([getattr(l, key)[k] for l in libs]) for k in names}
    var = cat("var", PROBES)
    meta = {**first.meta, "merged": [lib.meta for lib in libs]}
    return Library(np.concatenate([l.theta for l in libs]), np.concatenate([l.shape for l in libs]),
                   cat("feat", PROBES), {p: np.sqrt(v.mean(axis=0)) for p, v in var.items()},
                   cat("success", TASKS), first.actions.copy(), meta, var)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lib = merge([Library.load(p) for p in args.inputs])
    lib.save(args.out)
    print(f"Saved {len(lib.theta)} objects ({', '.join(np.unique(lib.shape))}) to {args.out}")


if __name__ == "__main__":
    main()
