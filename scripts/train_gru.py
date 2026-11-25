"""Train and evaluate learned beliefs from synthetic or recorded raw histories."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.belief.gru_ensemble import GRUEnsemble, mixture_logpdf
from probing.belief.seq_synthetic import HistoryDataset, synthetic_histories
from probing.types import ROOT, THETA_NAMES, load_config


def split_objects(data: HistoryDataset, rng: np.random.Generator) -> tuple[HistoryDataset, HistoryDataset]:
    """Keep all rows for an identical property vector in one partition."""
    objects, ids = np.unique(data.theta, axis=0, return_inverse=True)
    if len(objects) < 2:
        raise ValueError("Need at least two distinct theta vectors for held-out evaluation")
    heldout = rng.permutation(len(objects))[:max(1, len(objects) // 5)]
    test = np.isin(ids, heldout)
    return data.subset(~test), data.subset(test)


def evaluate(model: GRUEnsemble, train: HistoryDataset, test: HistoryDataset) -> dict:
    """Evaluate exact mixture densities and equal-tailed marginal intervals by prefix."""
    _, _, train_h = model.prefix_predictions(train.seq, train.probes)
    means, stds, test_h = model.prefix_predictions(test.seq, test.probes)
    counts = (test.probes >= 0).sum(1)
    train_counts = (train.probes >= 0).sum(1)
    report = {}
    for k in range(test.probes.shape[1] + 1):
        use = counts >= k
        if not use.any():
            continue
        truth = test.theta[use]
        mu, sd = means[:, use, k], stds[:, use, k]
        cdf = ndtr((truth - mu) / sd).mean(0)
        metrics = {"count": len(truth), "joint_nll": float(-mixture_logpdf(truth, mu, sd).mean()),
                   "rmse": np.sqrt(np.mean((truth - mu.mean(0))**2, axis=0)).tolist()}
        for level in (.5, .9):
            tail = (1 - level) / 2
            metrics[f"coverage_{int(level * 100)}"] = ((cdf >= tail) & (cdf <= 1-tail)).mean(0).tolist()
        # Fit an intercept and ridge slopes only on training states for this prefix.
        fit = train_counts >= k
        metrics["ridge_r2"] = [None] * len(THETA_NAMES)
        if fit.any() and len(truth) >= 2:
            x = train_h[:, fit, k].transpose(1, 0, 2).reshape(fit.sum(), -1).astype(float)
            z = test_h[:, use, k].transpose(1, 0, 2).reshape(use.sum(), -1)
            y = train.theta[fit]
            xbar = x.mean(0)
            x -= xbar
            slopes = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean(0)))
            errors = ((truth - ((z - xbar) @ slopes + y.mean(0)))**2).sum(0)
            total = ((truth - truth.mean(0))**2).sum(0)
            metrics["ridge_r2"] = [float(1-e/t) if t > 0 else None for e, t in zip(errors, total)]
        report[k] = metrics
    return report


def plot_metrics(report: dict, output: Path) -> None:
    for name in ("rmse", "ridge_r2", "coverage"):
        fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout="constrained")
        for i, (ax, prop) in enumerate(zip(axes.flat, THETA_NAMES)):
            if name == "coverage":
                for level in (50, 90):
                    line, = ax.plot(list(report), [v[f"coverage_{level}"][i] for v in report.values()],
                                    "o-", label=f"{level}% interval")
                    ax.axhline(level / 100, ls=":", color=line.get_color())
                ax.set_ylim(0, 1)
                ax.legend(fontsize=8)
            else:
                ax.plot(list(report), [v[name][i] for v in report.values()], "o-")
            ax.set(title=prop, xlabel="Observed probes", xticks=list(report), ylabel=name)
        fig.savefig(output / f"{name}.png", dpi=130)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="NPZ: theta (N,4), probes (N,T) IDs with trailing -1,"
                        " seq (N,T,64,12), T <= 4. IDs follow probing.types.PROBES.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/gru")
    parser.add_argument("--samples", type=int, default=3600, help="Synthetic training objects")
    parser.add_argument("--test-samples", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = np.random.SeedSequence(args.seed).spawn(2)
    train_rng, test_rng = map(np.random.default_rng, seeds)
    if args.data:
        train, test = split_objects(HistoryDataset.load(args.data), test_rng)
    else:
        train = synthetic_histories(args.samples, train_rng)
        test = synthetic_histories(args.test_samples, test_rng)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    model = GRUEnsemble(seed=args.seed, device=args.device)
    start = perf_counter()
    model.fit(train, epochs=args.epochs, batch_size=args.batch_size)
    duration = perf_counter() - start
    model.save(output / "ensemble.pt")
    report = evaluate(model, train, test)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    summary = {"source": str(args.data or "synthetic"), "seed": args.seed, "properties": THETA_NAMES,
               "epochs": args.epochs, "batch_size": args.batch_size, "members": len(model.members),
               "device": str(model.center.device), "train_histories": len(train.theta),
               "test_histories": len(test.theta), "training_seconds": duration,
               "git_head": rev.stdout.strip() or None, "nominal_config": load_config(),
               "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest() if args.data else None,
               "by_probe_count": report}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot_metrics(report, output)
    print(json.dumps({"training_seconds": duration, "by_probe_count": report}, indent=2))


if __name__ == "__main__":
    main()
