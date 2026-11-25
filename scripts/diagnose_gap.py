"""Summarize probe coverage, repeated probes, costs and outcomes from ladder logs."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.types import PROBES


def summarize(runs: list[Path], task: str, limit: int | None) -> pd.DataFrame:
    """Group paired episodes by policy and shape, including pooled summaries."""
    rows = []
    for run in runs:
        args = json.loads((run / "run.json").read_text())["args"]
        with (run / "episodes.jsonl").open() as log:
            for line in log:
                rec = json.loads(line)
                if rec["task"] != task or (limit is not None and rec["episode"] >= limit):
                    continue
                probes = rec["probes"]
                row = dict(run=run.name, belief=args["belief"], shape=rec["shape"],
                           selector=rec["selector"], penalty=rec["penalty"], n=1,
                           success=rec["success"], cost=rec["total_cost"],
                           repeat=len(set(probes)) < len(probes), full=len(set(probes)) == len(PROBES),
                           **{p: probes.count(p) for p in PROBES})
                rows.extend([row, row | {"shape": "ALL"}])
    groups = pd.DataFrame(rows).groupby(["run", "belief", "selector", "penalty", "shape"])
    result = groups.mean()
    result["n"] = groups.size()
    return result.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--task", default="carry_tilt")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.runs, args.task, args.limit).to_csv(args.output, index=False)
