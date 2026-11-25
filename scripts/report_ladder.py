"""Summarize a paired evaluation ladder and plot costs and probe choices."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.types import PROBES
from scripts.run_ladder_synthetic import summarize

KEYS = ["selector", "task", "penalty"]


def summarize_log(path: Path, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap success over paired seeds and episodes and aggregate by shape."""
    rows = []
    with path.open() as log:
        for line in log:
            rec = json.loads(line)
            rows.append({k: rec[k] for k in KEYS + ["seed", "episode", "shape", "success", "total_cost"]} |
                        dict(seconds=sum(rec["decision_seconds"]), decisions=len(rec["decision_seconds"]),
                             **{p: rec["probes"].count(p) for p in PROBES}))
    frame = pd.DataFrame(rows)
    summary = pd.DataFrame([
        dict(zip(KEYS, key), episodes=len(group)) | summarize(group, np.random.default_rng(821))
        for key, group in frame.groupby(KEYS)
    ])
    shapes = frame.groupby(KEYS + ["shape"], as_index=False).agg(
        episodes=("success", "size"), success=("success", "mean"), cost=("total_cost", "mean"))
    summary.to_csv(output / "summary.csv", index=False)
    shapes.to_csv(output / "per_shape.csv", index=False)
    return summary, shapes


def figures(summary: pd.DataFrame, shapes: pd.DataFrame, output: Path) -> None:
    tasks = summary.task.unique()
    fig, axes = plt.subplots(1, len(tasks), figsize=(5*len(tasks), 4), sharey=True, squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        for name, group in summary[summary.task == task].groupby("selector"):
            g = group.sort_values("cost")
            line, = ax.plot(g.cost, g.success, "o-", label=name, alpha=.8)
            ax.vlines(g.cost, g.ci_low, g.ci_high, color=line.get_color(), alpha=.5)
        ax.set(title=task, xlabel="Mean total probe cost", ylim=(-.025, 1.025))
    axes.flat[0].set_ylabel("Success (95% bootstrap CI)")
    axes.flat[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "success_cost.png", dpi=150)
    plt.close(fig)

    for kind, table in (("probe_choices", summary), ("per_shape", shapes)):
        height = max(3, .32 * len(summary) / len(tasks))
        fig, axes = plt.subplots(1, len(tasks), figsize=(6*len(tasks), height+1.5), squeeze=False)
        for ax, task in zip(axes.flat, tasks):
            g = table[table.task == task].copy()
            g["policy"] = [f"{s} (λ={v:g})" for s, v in zip(g.selector, g.penalty)]
            if kind == "probe_choices":
                counts = g.set_index("policy")[list(PROBES)]
                shares = counts.div(counts.sum(axis=1).clip(lower=1), axis=0)
                shares.plot.barh(stacked=True, ax=ax)
                xlabel = "Share of executed probes"
            else:
                g.pivot(index="policy", columns="shape", values="success").plot.barh(ax=ax)
                xlabel = "Mean task success"
            ax.set(title=task, ylabel="", xlabel=xlabel, xlim=(0, 1.02))
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f"{kind}.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", "--dir", type=Path, required=True, help="Directory with episodes.jsonl")
    out = parser.parse_args().output
    figures(*summarize_log(out / "episodes.jsonl", out), out)


if __name__ == "__main__":
    main()
