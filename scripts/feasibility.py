"""Probe histograms and paired oracle versus fixed-action checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.sim.probes import run_probe
from probing.sim.tasks import action_table, run_task
from probing.types import PROBES, ROOT, TASKS, THETA_NAMES, Theta, load_config


CASES = [(m, x) for m in (.10, .36) for x in (-.027, 0., .027)]
HISTOGRAM_PROBES = ["small_lift", "tilt"]


def probe_batch(args: tuple) -> tuple:
    case, i, seed, cfg = args
    m, x = CASES[case]
    theta = Theta(m, .65, x, 0.)
    return case, [run_probe(p, theta, np.random.default_rng([seed, case, i, j]), cfg).features
                  for j, p in enumerate(HISTOGRAM_PROBES)]


def task_batch(args: tuple) -> list:
    i, indices, seed, cfg = args
    rng = np.random.default_rng([seed, 701, i])
    theta = Theta.from_vec([rng.uniform(*cfg["prior"][k]) for k in THETA_NAMES])
    # Common random numbers across actions prevent oracle gain from lucky resets.
    return [[run_task(t, a, theta, np.random.default_rng([seed, 702, i, j]), cfg).success
             for a in indices[j]] for j, t in enumerate(TASKS)]


def library_row(args: tuple) -> tuple:
    """One exact support point plus independent sensor calibration and test trials."""
    index, seed, cfg = args
    rng = np.random.default_rng([seed, 703, index])
    theta = Theta.from_vec([rng.uniform(*cfg["prior"][k]) for k in THETA_NAMES])
    observations = []
    for probe in PROBES:
        clean = run_probe(probe, theta, rng, cfg, noise=False).features
        noisy = np.array([run_probe(probe, theta, rng, cfg).features for _ in range(5)])
        observations.append((clean, noisy[:-1].var(0, ddof=1), noisy[-1]))
    return theta.vec(), observations


def variance_check(rows: list) -> None:
    """Use the same diagonal observation likelihood as the fixed-support belief."""
    theta = np.stack([t for t, _ in rows])
    targets = ("mass", "friction", "com_y", "com_x")
    for j, (probe, target) in enumerate(zip(PROBES, targets)):
        clean, variance, test = map(np.stack, zip(*(obs[j] for _, obs in rows)))
        sigma2 = np.maximum(variance.mean(0), 1e-12)
        loglik = -.5 * np.sum((test[:, None] - clean[None, :])**2 / sigma2, axis=2)
        weights = np.exp(loglik - loglik.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        actual = theta[:, THETA_NAMES.index(target)]
        estimate = weights @ actual
        posterior = (weights * (actual[None, :] - estimate[:, None])**2).sum(1).mean()
        print(f"{probe} target={target} posterior/prior variance={posterior/actual.var():.3f} "
              f"estimation MSE/prior variance={np.mean((estimate-actual)**2)/actual.var():.3f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--theta", type=int, default=100)
    parser.add_argument("--actions", type=int, default=0, help="evenly sampled candidates per task (0 = all)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--support", type=int, default=0, help="optional small-library variance check")
    parser.add_argument("--seed", type=int, default=1801)
    parser.add_argument("--output", type=Path, default=ROOT/"results/feasibility")
    args = parser.parse_args()
    cfg = load_config()
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"seed={args.seed} repeats={args.repeats} theta={args.theta} support={args.support}", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.repeats:
            inputs = [(k, i, args.seed, cfg) for k in range(len(CASES)) for i in range(args.repeats)]
            rows = list(pool.map(probe_batch, inputs, chunksize=8))
            plot_features(rows, args.output)
        if args.theta:
            indices = []
            for t in TASKS:
                n = len(action_table(t, cfg))
                indices.append(np.linspace(0, n-1, min(n, args.actions or n), dtype=int))
            rows = list(pool.map(task_batch, [(i, indices, args.seed, cfg) for i in range(args.theta)]))
            for j, t in enumerate(TASKS):
                success = np.array([r[j] for r in rows])
                oracle = success.any(axis=1).mean()
                fixed = success.mean(axis=0)
                print(f"{t} actions={len(indices[j])} oracle={oracle:.1%} fixed={fixed.max():.1%} "
                      f"action={indices[j][fixed.argmax()]} gap={(oracle-fixed.max())*100:.1f} pp", flush=True)

        if args.support:
            inputs = [(i, args.seed, cfg) for i in range(args.support)]
            variance_check(list(pool.map(library_row, inputs, chunksize=2)))


def plot_features(rows: list, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [["Shoulder load change (Nm)", "Elbow load change (Nm)", "Vertical slip (m)"],
             ["Wrist load difference (Nm)", "Mean wrist load (Nm)", "Elbow load at negative tilt (Nm)"]]
    for j, p in enumerate(HISTOGRAM_PROBES):
        groups = [np.array([v[j] for k, v in rows if k == case]) for case in range(len(CASES))]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for k, values in enumerate(groups):
            for col, ax in enumerate(axes):
                ax.hist(values[:, col], bins=22, histtype="step", label=str(CASES[k]))
                ax.set_xlabel(names[j][col])
        axes[0].set_ylabel("Trials")
        axes[-1].legend(fontsize=7, title="(kg, offset m)")
        fig.tight_layout()
        fig.savefig(output/f"{p}.png", dpi=150)
        plt.close(fig)
        print(f"{p} pairwise absolute d' by feature, in order {names[j]}", flush=True)
        for a, b in combinations(range(len(groups)), 2):
            x, y = groups[a], groups[b]
            sd = np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1))/2)
            print(CASES[a], CASES[b], np.round(abs(x.mean(0)-y.mean(0))/sd, 2), flush=True)


if __name__ == "__main__":
    main()
