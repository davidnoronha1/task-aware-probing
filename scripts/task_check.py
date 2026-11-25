"""Measure per-shape task coverage and single-probe particle-filter uncertainty."""
import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.belief.particle import ParticleBelief
from probing.library.build import build
from probing.sim.probes import run_probe
from probing.sim.tasks import action_table, run_task
from probing.types import PROBES, ROOT, TASKS, THETA_NAMES, Theta, load_config


def sample_prior(shape: str, count: int, cfg: dict, rng: np.random.Generator) -> list[Theta]:
    bounds = np.array([cfg["prior"][name] for name in THETA_NAMES])
    return [Theta.from_vec(v, shape) for v in rng.uniform(*bounds.T, size=(count, 4))]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def task_statistics(shape: str, task: str, success: np.ndarray) -> dict:
    """Compare theta-specific and fixed choices using repeated-execution probabilities."""
    value = success.astype(float)
    oracle = value.max(axis=1)
    fixed = value.mean(axis=0)
    return dict(shape=shape, task=task, samples=value.shape[0], actions=value.shape[1],
                oracle=oracle.mean(), best_fixed=fixed.max(), fixed_index=int(fixed.argmax()),
                gap=oracle.mean()-fixed.max(), infeasible=np.mean(oracle < .5))


def combine(output: Path, shapes: list[str]) -> None:
    """Collect the separate per-shape measurements in three spreadsheet-ready tables."""
    for table in ("tasks", "probes", "timing"):
        rows = []
        for shape in shapes:
            with (output / f"{shape}_{table}.csv").open(newline="") as source:
                rows.extend(csv.DictReader(source))
        write_rows(output / f"{table}.csv", rows)


def carry_example(output: Path, cfg: dict, seed: int) -> None:
    """Matched load, friction, motion and effort; vary only weight and grasp locations."""
    table = action_table("carry_tilt", cfg)
    rows = []
    for x in (-.023, .023):
        for offset in (-.024, .016):
            index, = np.flatnonzero(np.all(np.isclose(table, [offset, -.55, 1.1]), axis=1))
            theta = Theta(.30, .65, x, 0.)
            trials = [run_task("carry_tilt", int(index), theta,
                               np.random.default_rng([seed, 4, i]), cfg) for i in range(12)]
            rows.append(dict(weight_x_m=x, grasp_offset_m=offset, jaw_torque_Nm=1.1,
                             repeats=len(trials), success=np.mean([r.success for r in trials]),
                             mean_max_slip_rad=np.mean([r.info["slip_rot"] for r in trials])))
    write_rows(output / "carry_slip.csv", rows)


def measure(shape: str, args: argparse.Namespace, cfg: dict, shape_id: int) -> None:
    """Build from noisy executions, then test each probe on fresh prior draws."""
    design, sim, evaluation = [np.random.default_rng([args.seed, shape_id, stream]) for stream in range(3)]
    objects = sample_prior(shape, args.samples, cfg, design)
    start = perf_counter()
    lib = build(objects, cfg, sim, workers=args.workers, n_noise_repeats=6, task_repeats=2)
    elapsed = perf_counter() - start
    lib.save(args.output / f"{shape}.npz")
    tasks = [task_statistics(shape, task, lib.success[task]) for task in TASKS]
    write_rows(args.output / f"{shape}_tasks.csv", tasks)
    write_rows(args.output / f"{shape}_timing.csv", [
        dict(shape=shape, samples=len(objects), workers=args.workers, noisy_repeats=6,
             task_repeats=2, seed=args.seed, wall_seconds=elapsed, seconds_per_object=elapsed/len(objects))])
    for row in tasks:
        print(f"{shape} {row['task']} oracle={row['oracle']:.1%} fixed={row['best_fixed']:.1%} "
              f"gap={100 * row['gap']:.1f} pp infeasible={row['infeasible']:.1%}", flush=True)
    print(f"{shape} {elapsed/len(objects):.3f} wall s/object", flush=True)
    prior = ParticleBelief(lib)
    variance = lib.theta.var(axis=0)
    evaluation_objects = sample_prior(shape, args.evaluations, cfg, evaluation)
    rows = []
    for probe in PROBES:
        post_var, squared_error = [], []
        for theta in evaluation_objects:
            posterior = prior.copy()
            posterior.update(probe, run_probe(probe, theta, evaluation, cfg))
            mean = posterior.mean()
            post_var.append(posterior.weights @ (lib.theta-mean)**2)
            squared_error.append((mean-theta.vec())**2)
        reduction = 1 - np.mean(post_var, axis=0)/variance
        mse_ratio = np.mean(squared_error, axis=0)/variance
        rows.append(dict(shape=shape, probe=probe, evaluations=args.evaluations,
                         **dict(zip(THETA_NAMES, reduction)),
                         **dict(zip(("mse_ratio_"+k for k in THETA_NAMES), mse_ratio))))
    write_rows(args.output / f"{shape}_probes.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true", help="combine existing CSVs without rebuilding")
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--evaluations", type=int, default=300)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=57413)
    parser.add_argument("--output", type=Path, default=ROOT / "results/task_check")
    parser.add_argument("--shapes", nargs="+", default=["box", "bottle", "tall_box", "wide_box"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    shapes = list(cfg["shapes"]) + list(cfg["heldout_shapes"])
    if not args.summarize:
        for shape in args.shapes:
            measure(shape, args, cfg, shapes.index(shape))
    combine(args.output, args.shapes)
    carry_example(args.output, cfg, args.seed)


if __name__ == "__main__":
    main()
