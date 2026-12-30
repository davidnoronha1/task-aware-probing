"""Noisy-ensemble statistics from the Python simulator, for web/test/parity.mjs.

The contact dynamics are chaotic at the level of floating-point summation order,
so the JS port is checked against the distribution of noisy outcomes rather
than bit-for-bit.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from probing.sim.probes import run_probe
from probing.sim.tasks import action_table, run_task
from probing.types import PROBES, TASKS, Theta, load_config

OBJECTS = [(.055, .55, 0., 0.), (.42, .55, .004, -.005), (.30, .30, -.022, -.012)]
ACTIONS = {"lift_place": [7, 31, 52], "push_to_target": [12, 33, 50], "carry_tilt": [10, 25, 40]}
RUNS = 24


def probe_job(args):
    i, p, seed = args
    return run_probe(p, Theta(*OBJECTS[i], "bottle"), np.random.default_rng(seed), load_config()).features


def task_job(args):
    i, t, a, seed = args
    r = run_task(t, a, Theta(*OBJECTS[i], "bottle"), np.random.default_rng(seed), load_config())
    return r.success, r.margin


if __name__ == "__main__":
    cfg = load_config()
    out = []
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        for i, theta in enumerate(OBJECTS):
            row = dict(theta=theta, probes={}, tasks={})
            for p in PROBES:
                f = np.array(list(pool.map(probe_job, [(i, p, s) for s in range(RUNS)])))
                row["probes"][p] = dict(mean=f.mean(0).tolist(), std=f.std(0, ddof=1).tolist())
            for t in TASKS:
                row["tasks"][t] = []
                for a in ACTIONS[t]:
                    r = np.array(list(pool.map(task_job, [(i, t, a, 1000 + s) for s in range(RUNS)])))
                    row["tasks"][t].append(dict(action=action_table(t, cfg)[a].tolist(),
                                                success=float(r[:, 0].mean()), median_margin=float(np.median(r[:, 1]))))
            out.append(row)
            print(row["theta"], {t: [x["success"] for x in v] for t, v in row["tasks"].items()}, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(dict(runs=RUNS, objects=out), indent=1))
