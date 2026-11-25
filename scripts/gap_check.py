"""Reality-gap check using the exact-theta nominal evaluations from scripts/task_check.py.

Select on the saved nominal repetitions, then execute with fresh paired seeds
at every level, including zero. Library sigmas are pooled within-object SDs.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.gap.world import gap_config
from probing.library.store import Library, metadata
from probing.sim.probes import run_probe
from probing.sim.tasks import action_table, run_task
from probing.types import PROBES, ROOT, TASKS, Theta

LEVELS = (0., .5, 1., 1.5)
FEATURES = {
    "small_lift": ("shoulder_load_delta", "elbow_load_delta", "vertical_slip"),
    "centre_push": ("displacement_x", "shoulder_load", "relative_hand_x"),
    "offcentre_push": ("yaw_delta", "displacement_x", "shoulder_load"),
    "tilt": ("wrist_load_difference", "mean_wrist_load", "elbow_load"),
}


def evaluate(job: tuple) -> tuple:
    """Replay the chosen actions and probe the same object in all four worlds."""
    theta, actions, seed, repeats = job
    success = np.zeros((len(LEVELS), len(TASKS)))
    features = []
    for level_id, level in enumerate(LEVELS):
        cfg = gap_config(level)
        for t, task in enumerate(TASKS):
            for rep in range(repeats):
                rng = np.random.default_rng([seed, t, rep])
                success[level_id, t] += run_task(task, actions[t], theta, rng, cfg).success / repeats
        features.append([run_probe(p, theta, np.random.default_rng([seed, len(TASKS), j]), cfg).features
                         for j, p in enumerate(PROBES)])
    return success, features


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libraries", type=Path, default=ROOT/"results/task_check")
    parser.add_argument("--output", type=Path, default=ROOT/"results/gap_check")
    parser.add_argument("--objects", type=int, default=60)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--repeats", type=int, default=2, help="fresh task executions per world")
    parser.add_argument("--seed", type=int, default=91027)
    args = parser.parse_args()
    if args.objects < 1 or args.repeats < 1:
        parser.error("objects and repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    nominal = gap_config(0.)
    tasks, shifts, selections = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for shape_id, shape in enumerate(("box", "bottle", "tall_box")):
            lib = Library.load(args.libraries/f"{shape}.npz")
            if lib.meta["config_hash"] != metadata(nominal, None, 0)["config_hash"]:
                raise ValueError(f"{shape} library has a different nominal configuration")
            if not np.all(lib.shape == shape):
                raise ValueError(f"Unexpected shape in {shape} library")
            for task in TASKS:
                np.testing.assert_array_equal(lib.actions[task], action_table(task, nominal))
            rng = np.random.default_rng([args.seed, shape_id])
            jobs = []
            for row in rng.choice(len(lib.theta), args.objects, replace=False):
                actions = []
                for task in TASKS:
                    scores = lib.success[task][row]
                    actions.append(int(rng.choice(np.flatnonzero(scores == scores.max()))))
                seed = int(rng.integers(2**63))
                jobs.append((Theta.from_vec(lib.theta[row], shape), actions, seed, args.repeats))
                selections.append(dict(shape=shape, row=int(row), seed=seed, **dict(zip(TASKS, actions))))
            results = list(pool.map(evaluate, jobs, chunksize=2))
            scores = np.stack([s for s, _ in results])
            for i, level in enumerate(LEVELS):
                for j, task in enumerate((*TASKS, "all")):
                    outcomes = scores[:, :, j] if j < len(TASKS) else scores.mean(axis=2)
                    delta = outcomes[:, 0] - outcomes[:, i]
                    tasks.append(dict(shape=shape, level=level, task=task,
                                      nominal=outcomes[:, 0].mean(), success=outcomes[:, i].mean(),
                                      loss_pp=100*delta.mean(), objects=args.objects))
                for p, probe in enumerate(PROBES):
                    delta = np.mean([f[i][p] - f[0][p] for _, f in results], axis=0)
                    for name, difference, sd in zip(FEATURES[probe], delta, lib.sigma[probe]):
                        if sd <= 0:
                            raise ValueError(f"Missing nominal noise variance for {shape}/{probe}/{name}")
                        shifts.append(dict(shape=shape, level=level, probe=probe, feature=name,
                                           mean_difference=difference, nominal_sigma=sd, shift_sigma=difference/sd))
            print(shape, [(r["level"], round(float(r["loss_pp"]), 1)) for r in tasks
                          if r["shape"] == shape and r["task"] == "all"], flush=True)
    write_csv(args.output/"oracle.csv", tasks)
    write_csv(args.output/"features.csv", shifts)
    write_csv(args.output/"selected_actions.csv", selections)
    loss = np.mean([r["loss_pp"] for r in tasks if r["level"] == 1 and r["task"] == "all"])
    report = dict(seed=args.seed, objects_per_shape=args.objects, task_repeats=args.repeats,
                  levels=LEVELS, workers=args.workers, pooled_loss_pp=loss, passed=bool(loss >= 10))
    (args.output/"gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
