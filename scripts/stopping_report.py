"""Summarise scripts/stopping_check.py output: VOI calibration and stopping-rule quality (RQ3).

Usage: scripts/stopping_report.py $DATA_ROOT/results/rq3/decisions_lambda0.08.jsonl [--fig out.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BINS = [-1e-9, 0.005, 0.02, 0.05, 0.1, 0.2, 1.0]


def boot(df: pd.DataFrame, col: str, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% CI, resampling episodes (object, task) as clusters."""
    groups = df.groupby(["index", "task"])[col].agg(["sum", "count"]).to_numpy()
    if not len(groups):
        return (np.nan,) * 3
    rng = np.random.default_rng(seed)
    pick = rng.integers(len(groups), size=(n, len(groups)))
    means = groups[pick, 0].sum(1) / groups[pick, 1].sum(1)
    return groups[:, 0].sum() / groups[:, 1].sum(), *np.percentile(means, [2.5, 97.5])


def fmt(t: tuple) -> str:
    return f"{100 * t[0]:+.1f} ({100 * t[1]:+.1f} to {100 * t[2]:+.1f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--fig", type=Path)
    args = ap.parse_args()
    lam = float(args.path.stem.split("lambda")[1])
    decisions = [json.loads(l) for l in open(args.path)]
    pairs = pd.DataFrame([dict(index=d["index"], task=d["task"], step=d["step"], probe=q, stop=d["choice"] == "act",
                               chosen=q == d["choice"], predicted=d["predicted"][q], realized=r,
                               net_realized=r - lam * d["cost"][q], net_predicted=d["predicted"][q] - lam * d["cost"][q])
                          for d in decisions for q, r in d["realized"].items()])
    pairs["bin"] = pd.cut(pairs.predicted, BINS)
    n_ep = len({(d["index"], d["task"]) for d in decisions})
    print(f"## λ = {lam}: {n_ep} episodes, {len(decisions)} decision points, {len(pairs)} branched probes\n")

    print("### Calibration: predicted VOI vs realized success gain (all decision points, all probes)\n")
    print("| Predicted VOI bin | n | Mean predicted | Realized (95% CI) |\n| --- | --- | --- | --- |")
    rows = []
    for b, g in pairs.groupby("bin", observed=True):
        r = boot(g, "realized")
        rows.append((g.predicted.mean(), *r))
        print(f"| {b} | {len(g)} | {100 * g.predicted.mean():.1f} | {fmt(r)} |")

    best = pairs.loc[pairs.groupby(["index", "task", "step"]).net_predicted.idxmax()]
    print("\n### Decisions (points of success; net = gain − λ·cost)\n")
    print("| Decision | n | Probe | Predicted gain | Realized gain (95% CI) | Realized net (95% CI) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for label, g in (("continue → chosen probe", best[~best.stop]),
                     ("stop → best-predicted remaining probe", best[best.stop])):
        print(f"| {label} | {len(g)} | | {100 * g.predicted.mean():.1f} | {fmt(boot(g, 'realized'))} | {fmt(boot(g, 'net_realized'))} |")
    stops = pairs[pairs.stop]
    for q, g in stops.groupby("probe"):
        print(f"| stop → {q} instead | {len(g)} | {q} | {100 * g.predicted.mean():.1f} | {fmt(boot(g, 'realized'))} | {fmt(boot(g, 'net_realized'))} |")
    print("\n### By task (stop decisions, best-predicted remaining probe)\n")
    print("| Task | Stops | Mean probes before stop | Predicted gain | Realized gain | Realized net |\n| --- | --- | --- | --- | --- | --- |")
    for t, g in best[best.stop].groupby("task"):
        print(f"| {t} | {len(g)} | {g.step.mean():.2f} | {100 * g.predicted.mean():.1f} | {fmt(boot(g, 'realized'))} | {fmt(boot(g, 'net_realized'))} |")
    print("\n### Continue decisions by task (chosen probe)\n")
    print("| Task | n | Predicted gain | Realized gain | Realized net |\n| --- | --- | --- | --- | --- |")
    for t, g in best[~best.stop].groupby("task"):
        print(f"| {t} | {len(g)} | {100 * g.predicted.mean():.1f} | {fmt(boot(g, 'realized'))} | {fmt(boot(g, 'net_realized'))} |")

    if args.fig:
        rows = np.array(rows)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.errorbar(100 * rows[:, 0], 100 * rows[:, 1], yerr=[100 * (rows[:, 1] - rows[:, 2]), 100 * (rows[:, 3] - rows[:, 1])],
                    fmt="o-", color="#c2410c", capsize=3, label="task-aware VOI")
        lim = [min(0, 100 * rows[:, 2].min()) - 1, 100 * max(rows[:, 0].max(), rows[:, 3].max()) + 2]
        ax.plot(lim, lim, "--", color="#6b7280", lw=1, label="perfect calibration")
        ax.set_xlabel("predicted success gain of probe (points)")
        ax.set_ylabel("realized success gain (points)")
        ax.set_title(f"VOI calibration, PF, λ = {lam}")
        ax.grid(alpha=.3); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(args.fig, dpi=150)
        print(f"\n{args.fig}")


if __name__ == "__main__":
    main()
