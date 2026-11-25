"""RQ2: does the chosen probe sequence depend on the task? Stacked bars + table from episodes.jsonl.

For each condition and each adaptive selector at one penalty, reports per task: the share of
episodes that run each probe, the mean number of probes, and how often the same object gets a
different probe *set* under different tasks.
Usage: scripts/probe_choice.py --results $DATA_ROOT/results/final --out results/figures_final
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROBES = ("small_lift", "centre_push", "offcentre_push", "tilt")
TASKS = ("lift_place", "push_to_target", "carry_tilt")
SHORT = {"lift_place": "lift", "push_to_target": "push", "carry_tilt": "carry"}
COLORS = {"small_lift": "#c2410c", "centre_push": "#2563eb", "offcentre_push": "#7c3aed", "tilt": "#16a34a"}
CONDITIONS = {"PF, nominal": "pf_test_nominal", "GRU, nominal": "gru_test_nominal",
              "GRU, gap 30%": "gru_test_reality_gap_030"}
SELECTORS = {"task_aware": 0.08, "info_gain": 0.8}  # mid-λ for each (similar mean cost)


def load(path: Path) -> dict:
    """(selector, task) -> {object index: probe list} at the chosen penalty."""
    out = defaultdict(dict)
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            sel = e["selector"]
            if sel in SELECTORS and abs(e["penalty"] - SELECTORS[sel]) < 1e-9 and e["seed"] == 0:
                out[sel, e["task"]][e["true_index"]] = e["probes"]
    return out


def summarise(eps: dict) -> tuple[dict, list[str]]:
    rows, lines = {}, []
    for sel in SELECTORS:
        for task in TASKS:
            d = eps.get((sel, task), {})
            n = max(len(d), 1)
            rows[sel, task] = {p: sum(p in ps for ps in d.values()) / n for p in PROBES}
            npr = np.mean([len(ps) for ps in d.values()]) if d else float("nan")
            lines.append(f"| {sel} | {SHORT[task]} | " + " | ".join(f"{100 * rows[sel, task][p]:.0f}" for p in PROBES)
                         + f" | {npr:.2f} |")
        common = set.intersection(*(set(eps.get((sel, t), {})) for t in TASKS))
        diff = sum(len({frozenset(eps[sel, t][i]) for t in TASKS}) > 1 for i in common)
        lines.append(f"| {sel} | same object, probe set differs across tasks | {100 * diff / max(len(common), 1):.0f}% of {len(common)} | | | | |")
    return rows, lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(4.4 * len(CONDITIONS), 3.8), sharey=True)
    for ax, (cond, run) in zip(axes, CONDITIONS.items()):
        rows, lines = summarise(load(args.results / run / "episodes.jsonl"))
        print(f"\n### {cond}\n| Selector | Task | " + " | ".join(PROBES) + " | Mean probes |")
        print("|" + " --- |" * (len(PROBES) + 3))
        print("\n".join(lines))
        x, labels, width = 0.0, [], 0.18
        for si, sel in enumerate(SELECTORS):
            for ti, task in enumerate(TASKS):
                pos = ti + si * 4
                for pi, p in enumerate(PROBES):
                    ax.bar(pos + (pi - 1.5) * width, 100 * rows[sel, task][p], width, color=COLORS[p],
                           label=p if (si, ti) == (0, 0) and ax is axes[0] else None)
        ax.set_xticks([0, 1, 2, 4, 5, 6], [f"{SHORT[t]}" for t in TASKS] * 2)
        ax.text(1, -22, "task-aware", ha="center"); ax.text(5, -22, "info gain", ha="center")
        ax.set_title(cond); ax.grid(axis="y", alpha=.3); ax.set_ylim(0, 100)
    axes[0].set_ylabel("episodes using probe (%)")
    fig.legend(loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .04, 1, .92))
    path = args.out / "probe_choice.png"
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    main()
