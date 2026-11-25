"""Matched-cost comparison of two selectors: mean success over a shared probe-cost range.

Each selector's success-vs-cost curve (one point per lambda, plus the no-probing point at cost 0)
is linearly interpolated; the difference of the curve means over [lo, hi] is reported, with a
paired bootstrap over test objects for the 95% CI.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def curves(ep: pd.DataFrame, task: str, selector: str):
    """Return (costs, success-matrix objects x lambdas) incl. the shared no-probe point."""
    e = ep[ep.task == task]
    none = e[e.selector == "none"].set_index("true_index").success.astype(float)
    s = e[e.selector == selector]
    pens = sorted(s.penalty.unique(), reverse=True)  # high lambda = low cost first
    cols, costs = [none], [0.0]
    for p in pens:
        x = s[s.penalty == p].set_index("true_index")
        cols.append(x.success.astype(float)); costs.append(x.total_cost.mean())
    m = pd.concat(cols, axis=1).dropna()
    return np.array(costs), m.to_numpy()


def mean_over(costs, succ, lo, hi):
    order = np.argsort(costs)
    grid = np.linspace(lo, hi, 50)
    return np.interp(grid, costs[order], succ[order]).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--a", default="task_aware")
    ap.add_argument("--b", default="info_gain")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for run in args.runs:
        ep = pd.read_json(run / "episodes.jsonl", lines=True)
        for task in sorted(ep.task.unique()):
            ca, A = curves(ep, task, args.a)
            cb, B = curves(ep, task, args.b)
            n = min(len(A), len(B))
            A, B = A[:n], B[:n]
            lo, hi = 0.0, min(ca.max(), cb.max())
            def diff(idx):
                return (mean_over(ca, A[idx].mean(0), lo, hi) - mean_over(cb, B[idx].mean(0), lo, hi))
            d = diff(np.arange(n))
            boots = [diff(rng.integers(0, n, n)) for _ in range(args.boot)]
            rows.append(dict(run=run.name, task=task, cost_range=f"0-{hi:.2f}",
                             a=round(100 * mean_over(ca, A.mean(0), lo, hi), 1),
                             b=round(100 * mean_over(cb, B.mean(0), lo, hi), 1),
                             diff_pp=round(100 * d, 1), ci_low=round(100 * np.percentile(boots, 2.5), 1),
                             ci_high=round(100 * np.percentile(boots, 97.5), 1)))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
