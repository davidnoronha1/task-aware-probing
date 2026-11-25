"""Run the paired synthetic ladder and regenerate its tables and figures."""
import os
# Small batched planner matmuls run faster on one BLAS thread.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probing.episode import run
from probing.library.synthetic import generate
from probing.selection import SELECTORS, Selector
from probing.types import PROBES, TASKS, load_config


def summarize(group: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Hierarchical percentile bootstrap, resampling both seeds and their episodes."""
    data = group.pivot(index="seed", columns="episode", values="success").to_numpy()
    seeds, episodes = data.shape
    sampled = data[rng.integers(seeds, size=(1000, seeds, 1)),
                   rng.integers(episodes, size=(1000, seeds, episodes))]
    low, high = np.quantile(sampled.mean(axis=(1, 2)), [.025, .975])
    return dict(success=data.mean(), ci_low=low, ci_high=high, cost=group.total_cost.mean(),
                decision_ms=1000 * group.seconds.sum() / group.decisions.sum(),
                **{p: group[p].sum() for p in PROBES})


def figures(summary: pd.DataFrame, output: Path, headline: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, task in zip(axes, TASKS):
        for name, group in summary[summary.task == task].groupby("selector"):
            g = group.sort_values("cost")
            ax.plot(g.cost, g.success, "o-", label=name, markersize=4)
            ax.vlines(g.cost, g.ci_low, g.ci_high, alpha=.45, color=ax.lines[-1].get_color())
        ax.set(title=task, xlabel="Mean total probe cost", ylim=(-.02, 1.02))
    axes[0].set_ylabel("Held-out success (95% bootstrap CI)")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "success_cost.png", dpi=160)
    plt.close(fig)
    g = summary[(summary.selector == "task_aware") & (summary.penalty == headline)].set_index("task")
    counts = g.loc[list(TASKS), list(PROBES)]
    shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    ax = shares.plot.bar(stacked=True, rot=0, figsize=(8, 4))
    ax.set(xlabel="", ylabel="Share of executed probes", ylim=(0, 1),
           title=f"Task-aware probe choices (λ = {headline:g})")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.figure.tight_layout()
    ax.figure.savefig(output / "probe_choices.png", dpi=160)
    plt.close(ax.figure)


def _seed_episodes(job: tuple) -> list[dict]:
    lib, truth, cfg, args, seed = job
    records = []
    for name in SELECTORS:
        penalties = (args.info_penalties if name == "info_gain" else args.penalties
                     if name.startswith("task_aware") else [0.])
        for penalty in penalties:
            selector = Selector(name, cfg, penalty, args.m, args.inner_m)
            for t in TASKS:
                for episode in range(args.episodes):
                    i = seed * args.episodes + episode
                    rng = np.random.default_rng([801, seed, episode])
                    rec = run(selector, t, lib, truth, i, rng)
                    rec.update(seed=seed, episode=episode, penalty=penalty)
                    records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support", type=int, default=512)
    parser.add_argument("--episodes", type=int, default=300, help="per seed, task and policy")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--penalties", type=float, nargs="+", default=[.03, .12, .30])
    parser.add_argument("--info-penalties", type=float, nargs="+", default=[.3, 1.2, 3.])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--m", type=int, default=12)
    parser.add_argument("--inner-m", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/synthetic")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    n_test = args.seeds * args.episodes
    full = generate(args.support + n_test, np.random.default_rng(790), cfg)
    full.save(out / "library.npz")
    lib = full.subset(np.arange(args.support))
    truth = full.subset(np.arange(args.support, args.support + n_test))
    gaps = []
    for t in TASKS:
        v = truth.success[t]
        gaps.append(dict(task=t, oracle=v.max(axis=1).mean(), best_fixed=v.mean(axis=0).max()))
    pd.DataFrame(gaps).to_csv(out / "oracle_gap.csv", index=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    manifest = dict(args=vars(args), config=cfg, library_seed=790, test_offset=args.support,
                    git_hash=revision.stdout.strip() or None,
                    library_sha256=hashlib.sha256((out / "library.npz").read_bytes()).hexdigest())
    (out / "run.json").write_text(json.dumps(manifest, indent=2, default=str))
    jobs = [(lib, truth, cfg, args, seed) for seed in range(args.seeds)]
    rows = []
    with ProcessPoolExecutor(min(args.seeds, args.workers)) as pool:
        with (out / "episodes.jsonl").open("w") as log:
            for records in pool.map(_seed_episodes, jobs):
                for rec in records:
                    print(json.dumps(rec), file=log)
                    rows.append({k: rec[k] for k in ("selector", "task", "seed", "episode",
                                                      "penalty", "success", "total_cost")} |
                                dict(seconds=sum(rec["decision_seconds"]), decisions=len(rec["decision_seconds"]),
                                     **{p: rec["probes"].count(p) for p in PROBES}))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "episodes.csv", index=False)
    keys = ["selector", "task", "penalty"]
    records = [dict(zip(keys, key)) | summarize(group, np.random.default_rng(821))
               for key, group in frame.groupby(keys)]
    summary = pd.DataFrame(records)
    summary.to_csv(out / "summary.csv", index=False)
    figures(summary, out, args.penalties[len(args.penalties) // 2])


if __name__ == "__main__":
    main()
