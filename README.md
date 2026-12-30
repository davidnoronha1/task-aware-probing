# Task-Aware Physical Probing

A simulated SO-101 robot arm that decides **whether to poke an unfamiliar object, which test to run, and when to stop**, based on how much each test is expected to help with the task it actually has to do next.

<!-- TODO: add a frame or GIF from scripts/render_demo.py (prior-only vs task-aware episode side by side) -->

## The idea in plain terms

Hand a robot a closed box. It can see the shape, but not how heavy it is, how slippery it is, or whether the weight inside sits off-centre. Those hidden properties decide whether a grasp slips, how far a push sends the box, or whether it twists when tilted.

The robot can spend a little time on quick "probes" before acting: lift the object slightly, push it at the centre, push it off-centre, or grasp and tilt it. Each probe costs time. The question is which ones are worth running.

The answer depends on the task:

- To **lift and place** it, mass and centre of mass matter most.
- To **push it to a target**, friction and mass matter most.
- To **carry it while tilting**, the centre-of-mass offset matters most.

This project scores each probe by its *value of information for the current task*: how much it is expected to raise the chance of success, minus its cost. The robot runs the best probe, updates its belief about the object, and stops as soon as no probe is worth its cost. That is compared with choosing probes to learn as much as possible about the object in general (information gain), and with no-probing, random, all-probes and oracle baselines.

The arm has only what cheap hobby servos report: noisy joint encoders and coarse load readings. It has no force/torque sensor.

## Results (simulation only)

Full write-up: [`REPORT.md`](REPORT.md). Detailed tables and the CPU replication: [`RESULTS.md`](RESULTS.md). The main GPU evaluation uses 1,500 held-out objects and three tasks, with probes and actions executed in live simulation.

- **Task-aware probing helps, modestly.** At matched probe cost it beats information gain by a median of 1.9 percentage points. Ten of twelve primary comparisons have paired 95% bootstrap intervals above zero. The sign held in all 27 CPU repeat runs.
- **Probe choice really does depend on the task.** The same object got a different probe set across tasks in 94–97% of cases for task-aware selection, versus 60–79% for information gain.
- **The stopping rule is right on average.** When it says stop, one more probe loses 4.8–9.9 points after cost. The predicted gains are still optimistic.
- **Under a simulated reality gap** (backlash, mis-scaled load readings, changed contact), a learned belief that uses all probes reaches 74% on push, versus 57% for an oracle that knows the true properties but plans with nominal physics.
- **Limits:** everything is in simulation, the gain from choosing probes *for the task* is smaller than the gain from probing at all, and wide-box carry stays far below the oracle (40% vs 89%).

![Success versus probe cost for the primary conditions](results/figures_g5/success_vs_cost.png)

![Which probes are chosen for each task](results/figures_g5/probe_choice.png)

## How it works

- **Simulator** (`probing/sim/`). MuJoCo scene with the SO-101 MJCF from TheRobotStudio, a shell object with a hidden point mass, per-object friction and centre of mass. Servo-like sensing: 4096-tick encoders, low-passed and quantised load, noisy object pose. Four scripted probes and three tasks, each task with a discrete table of 54–60 open-loop actions designed so that cautious "always safe" actions also fail.
- **Property library** (`probing/library/`). Instead of simulating inside the decision loop, thousands of objects per shape are simulated offline: probe features plus per-action success rates. A belief is then a weight vector over this library, so belief updates and value-of-information estimates are vectorised NumPy.
- **Beliefs** (`probing/belief/`). An explicit particle filter on hand-designed probe features (with an optional outlier-robust variant), and an ensemble of five GRUs reading raw servo time series and predicting a Gaussian over the hidden properties.
- **Planner and selection** (`probing/planner.py`, `probing/selection.py`, `probing/episode.py`). Argmax expected success over the action table; task-aware VOI, information-gain, random, fixed, none, oracle and two-step lookahead selectors.
- **Reality-gap world** (`probing/gap/`). Perturbed actuators, sensing and contact, used only at evaluation time and never seen by the belief or planner (enforced by a test).
- **GPU backend** (`probing/gpu/`, `probing/batched_*.py`). The same probes and tasks on MuJoCo Warp, thousands of worlds in parallel, with a parity script against the CPU reference.

## Tech stack

Python 3.10, MuJoCo 3.17, MuJoCo Warp / NVIDIA Warp (optional GPU backend), NumPy, SciPy, PyTorch, pandas, matplotlib, pytest.

## Project structure

```
probing/
  sim/          MuJoCo SO-101 scene, sensors, controller, probes, tasks, rendering
  gpu/          batched MuJoCo Warp port of probes and tasks
  library/      offline property library build/store
  belief/       particle filter, robust PF, GRU ensemble
  gap/          reality-gap evaluation world
  planner.py, selection.py, episode.py, batched_episode.py
configs/        nominal world, sensor-noise sweep, reality-gap levels
scripts/        library build, ladders (CPU/GPU), GRU data + training, stopping check, figures, demo
tests/          pytest suite (CPU; Warp tests run on Warp's CPU device)
assets/so101/   SO-101 MJCF and meshes (from TheRobotStudio/SO-ARM100)
results/        report figures (raw results and libraries are not tracked)
REPORT.md       technical report
RESULTS.md      dated results log (CPU and GPU runs)
GPU_BACKEND.md  design and parity notes for the MuJoCo Warp backend
RELATED_WORK.md related-work notes
```

## Setup

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements.txt
# optional: GPU backend and demo video rendering
.venv/bin/pip install mujoco-warp==3.17.0 warp-lang==1.19.0 imageio-ffmpeg

.venv/bin/python -m pytest -q tests

# Build a small training library for one shape
.venv/bin/python scripts/build_library.py --shapes box --n 200 --split train --out results/libraries/train.npz
```

The full GPU pipeline (library builds, GRU training, policy ladders, stopping-rule check, figures) is described in section 6 of [`REPORT.md`](REPORT.md). Its shell scripts in `scripts/g5/` write large outputs under `$DATA_ROOT` (default `./data`) and expect a CUDA GPU.

## Credits

The SO-101 MJCF model and meshes in `assets/so101/` come from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`Simulation/SO101/`) and are distributed under that project's Apache License 2.0; see [`assets/so101/SOURCE.md`](assets/so101/SOURCE.md). Simulation uses [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

## License

The code in this repository is released under the [MIT License](LICENSE). The bundled SO-101 assets keep their original Apache-2.0 license.
