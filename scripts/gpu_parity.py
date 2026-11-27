"""Compare paired object-level responses and action success across physics engines."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.gpu import run_probes, run_tasks
from probing.sim.tasks import action_table
from probing.types import PROBES, TASKS, THETA_NAMES, load_config


def correlation(x, y) -> float:
    """Correlation is undefined for a constant response."""
    return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else np.nan


def compare(backend: str, shape: str, n: int, repeats: int, out: Path) -> None:
    cfg = load_config()
    rng = np.random.default_rng(56021)
    lo, hi = np.array([cfg["prior"][key] for key in THETA_NAMES]).T
    theta = rng.uniform(lo, hi, (n, 4))
    rows = []
    out.mkdir(parents=True, exist_ok=True)

    def record(**values):
        rows.append(dict(shape=shape, backend=backend, n=n, repeats=repeats, **values))
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (out/f"{shape}_{backend}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(values, flush=True)

    for probe in PROBES:
        repeated = np.repeat(theta, repeats, axis=0)
        seeds = rng.bit_generator.random_raw(n*repeats)
        features = []
        for engine in (backend, "reference"):
            tic = perf_counter()
            batch = run_probes(probe, shape, repeated, seeds, cfg, backend=engine)
            if engine == backend:
                seconds = perf_counter()-tic
            features.append(np.stack([r.features for r in batch]).reshape(n, repeats, -1))
        gpu, cpu = features
        diff = (gpu-cpu).mean((0, 1))
        sigma = np.sqrt(np.mean([x.var(1, ddof=1) for x in features], axis=(0, 1)))
        for i in range(len(diff)):
            record(primitive=probe, feature=i, pooled_sigma=sigma[i], mean_difference=diff[i],
                   difference_in_sigma=diff[i]/sigma[i] if sigma[i] else np.nan,
                   correlation=correlation(gpu.mean(1)[:, i], cpu.mean(1)[:, i]), seconds=seconds)

    for task in TASKS:
        actions = np.linspace(0, len(action_table(task, cfg))-1, 8, dtype=int)
        indices = np.repeat(actions, n)
        seeds = rng.bit_generator.random_raw(len(indices))
        outcomes = []
        for engine in (backend, "reference"):
            tic = perf_counter()
            batch = run_tasks(task, shape, np.tile(theta, (len(actions), 1)), indices, seeds,
                              cfg, backend=engine)
            if engine == backend:
                seconds = perf_counter()-tic
            outcomes.append(np.array([r.success for r in batch]).reshape(len(actions), n))
        gpu, cpu = outcomes
        record(primitive=task, agreement=np.mean(gpu == cpu),
               correlation=correlation(gpu.mean(1), cpu.mean(1)), seconds=seconds)
        for action, g, c in zip(actions, gpu, cpu):
            record(primitive=task, action=action, backend_rate=g.mean(), reference_rate=c.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gpu", "warp_cpu"], default="gpu")
    parser.add_argument("--shape", required=True)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.n < 2 or args.repeats < 2:
        parser.error("At least two objects and two repeats are needed for parity statistics")
    compare(args.backend, args.shape, args.n, args.repeats, args.out)
