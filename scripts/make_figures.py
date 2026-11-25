"""Headline figures from ladder summaries: success vs. probe cost, per task and condition.

Each condition merges several run directories (a main ladder plus extra-lambda runs).
Usage: scripts/make_figures.py --results $DATA_ROOT/results/final --out results/figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TASKS = ("lift_place", "push_to_target", "carry_tilt")
TITLES = {"lift_place": "Lift and place", "push_to_target": "Push to target", "carry_tilt": "Carry and tilt"}
CONDITIONS = {  # label -> run directories merged (final robust runs, results/final)
    "PF, nominal": ["pf_test_nominal"],
    "GRU, nominal": ["gru_test_nominal"],
    "PF, gap 30%": ["pf_test_reality_gap_030"],
    "GRU, gap 30%": ["gru_test_reality_gap_030"],
    "PF, held-out wide box": ["pf_heldout_wide"],
}
CURVES = {"task_aware": ("Task-aware", "#c2410c", "o"), "info_gain": ("Information gain", "#2563eb", "s")}
POINTS = {"none": ("No probing", "#6b7280", "x"), "random": ("Random", "#a3a3a3", "v"),
          "fixed": ("All probes", "#111827", "D"), "oracle": ("Oracle", "#16a34a", "*")}


def load(results: Path, runs: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(results / r / "summary.csv") for r in runs if (results / r / "summary.csv").exists()]
    d = pd.concat(frames, ignore_index=True)
    return d.drop_duplicates(["selector", "task", "penalty"], keep="first")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(CONDITIONS), len(TASKS), figsize=(13, 3.2 * len(CONDITIONS)),
                             sharex=True, sharey="col")
    for row, (cond, runs) in enumerate(CONDITIONS.items()):
        d = load(args.results, runs)
        for col, task in enumerate(TASKS):
            ax = axes[row, col]
            t = d[d.task == task]
            for sel, (name, color, marker) in CURVES.items():
                c = t[t.selector == sel].sort_values("cost")
                ax.plot(c.cost, 100 * c.success, marker=marker, color=color, label=name, lw=1.8, ms=5)
                ax.fill_between(c.cost, 100 * c.ci_low, 100 * c.ci_high, color=color, alpha=.12, lw=0)
            for sel, (name, color, marker) in POINTS.items():
                p = t[t.selector == sel]
                if len(p):
                    ax.errorbar(p.cost.to_numpy(), 100 * p.success.to_numpy(), yerr=[100 * (p.success - p.ci_low).to_numpy(), 100 * (p.ci_high - p.success).to_numpy()],
                                fmt=marker, color=color, label=name, ms=7, capsize=2)
            ax.grid(alpha=.3)
            if row == 0:
                ax.set_title(TITLES[task])
            if col == 0:
                ax.set_ylabel(f"{cond}\nsuccess (%)")
            if row == len(CONDITIONS) - 1:
                ax.set_xlabel("mean probe cost per episode")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
    fig.tight_layout(rect=(0, .04, 1, 1))
    path = args.out / "success_vs_cost.png"
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    main()
