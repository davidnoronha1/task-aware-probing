# Task-Aware Physical Probing

A simulated SO-101 robot arm that decides **whether to poke an unfamiliar object, which test to run, and when to stop**, based on how much each test is expected to help with the task it actually has to do next.

**[Live demo →](https://task-aware-probing.neswk.workers.dev)** MuJoCo compiled to WebAssembly runs the same SO-101 scene in your browser. Pick a task and a hidden bottle, then watch the arm score each probe, update its belief and decide when to stop.

| Lift and place | Push to target | Carry and tilt |
|:---:|:---:|:---:|
| [![Lift and place: prior only vs task-aware probing](docs/media/lift_place.gif)](docs/media/lift_place.mp4) | [![Push to target: prior only vs task-aware probing](docs/media/push_to_target.gif)](docs/media/push_to_target.mp4) | [![Carry and tilt: prior only vs task-aware probing](docs/media/carry_tilt.gif)](docs/media/carry_tilt.mp4) |

![Final frames of all nine paired episodes](docs/media/comparison_grid.png)

Each clip shows the same bottle and task seed twice. On the left the robot acts on the prior. On the right it first runs the probes that task-aware selection picks. Each clip covers an empty, a full and a side-weighted bottle. The examples were chosen for contrast (`scripts/render_demo.py`), so they illustrate the method and are not a sample of its success rate. Click a clip for the MP4.

In the grid of final frames, rows are the empty, full and side-weighted bottles and columns the three tasks. Under each frame: the probes run, the belief's mean mass and centre of mass (CoM), the chosen action (`A` and its index in the task's action table, then its parameters), the outcome, and the scored quantity against its tolerance. That quantity is placement error, push error or yaw, or grip slip; lower is better, and success needs it within the limit. The green disc in push frames is the target.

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

**Reading the numbers.** *Success* is the percentage of episodes that meet the task's tolerance; higher is better. *Probe cost* is the summed cost of the probes run (small lift 1.0, each push 0.5, tilt 1.5, so all four cost 3.5); lower is cheaper. λ is the price charged per unit of cost, so a higher λ means fewer probes. Differences are in percentage points. *Matched cost* compares two selectors by averaging each success-versus-cost curve over the cost range both reach; a positive difference favours task-aware. *PF* is the particle-filter belief, *GRU* the learned belief, *gap 30%* the perturbed reality-gap world, and the *oracle* plans with the true hidden properties but nominal-physics success tables.

Full write-up: [`REPORT.md`](REPORT.md). Detailed tables and the CPU replication: [`RESULTS.md`](RESULTS.md). The main GPU evaluation uses 1,500 held-out objects and three tasks, with probes and actions executed in live simulation.

- **Task-aware probing helps, modestly.** At matched probe cost it beats information gain by a median of 1.9 percentage points. Ten of twelve primary comparisons have paired 95% bootstrap intervals above zero. The sign held in all 27 CPU repeat runs.
- **Probe choice really does depend on the task.** The same object got a different probe set across tasks in 94–97% of cases for task-aware selection, versus 60–79% for information gain.
- **The stopping rule is right on average.** When it says stop, one more probe loses 4.8–9.9 points after cost. The predicted gains are still optimistic.
- **Under a simulated reality gap** (backlash, mis-scaled load readings, changed contact), a learned belief that uses all probes reaches 74% on push, versus 57% for an oracle that knows the true properties but plans with nominal physics.
- **Limits:** everything is in simulation, the gain from choosing probes *for the task* is smaller than the gain from probing at all, and wide-box carry stays far below the oracle (40% vs 89%).

![Success versus probe cost for the four primary conditions and the held-out wide box](results/figures_g5/success_vs_cost.png)

*Success (%, y) against mean probe cost per episode (x) for each task (columns) and belief and world (rows). **Up and to the left is better.** Each dot on the task-aware (orange) and information-gain (blue) curves is one λ setting. Single markers are baselines: no probing (grey ×), random probes (grey ▽), all four probes (black ◆) and the oracle (green ★), which does not probe and so sits at cost 0. Shaded bands and error bars are 95% bootstrap intervals over test objects. Each column has its own y range. The bottom row is the held-out wide box with the pooled-shape belief, where probing can mislead: on push, task-aware falls below no probing. Takeaway: orange sits on or above blue in most panels, with the largest gap at low to mid cost.*

![Which probes are chosen for each task](results/figures_g5/probe_choice.png)

*Percentage of episodes that ran each probe (y; colours are the four probes) for each task, under task-aware selection (λ = 0.08, left group) and information gain (λ = 0.8, right group), which have similar mean cost. An episode can run several probes, so bars need not sum to 100%. There is no better direction here: the question is whether the mix changes with the task. Takeaway: task-aware changes its probes per task (the PF runs tilt in 97% of lift episodes but 28% of push episodes), while information gain's three groups look nearly identical.*

## How it works

- **Simulator** (`probing/sim/`). MuJoCo scene with the SO-101 MJCF from TheRobotStudio, a shell object with a hidden point mass, per-object friction and centre of mass. Servo-like sensing: 4096-tick encoders, low-passed and quantised load, noisy object pose. Four scripted probes and three tasks, each task with a discrete table of 54–60 open-loop actions designed so that cautious "always safe" actions also fail.
- **Property library** (`probing/library/`). Instead of simulating inside the decision loop, thousands of objects per shape are simulated offline: probe features plus per-action success rates. A belief is then a weight vector over this library, so belief updates and value-of-information estimates are vectorised NumPy.
- **Beliefs** (`probing/belief/`). An explicit particle filter on hand-designed probe features (with an optional outlier-robust variant), and an ensemble of five GRUs reading raw servo time series and predicting a Gaussian over the hidden properties.
- **Planner and selection** (`probing/planner.py`, `probing/selection.py`, `probing/episode.py`). Argmax expected success over the action table; task-aware VOI, information-gain, random, fixed, none, oracle and two-step lookahead selectors.
- **Reality-gap world** (`probing/gap/`). Perturbed actuators, sensing and contact, used only at evaluation time and never seen by the belief or planner (enforced by a test).
- **GPU backend** (`probing/gpu/`, `probing/batched_*.py`). The same probes and tasks on MuJoCo Warp, thousands of worlds in parallel, with a parity script against the CPU reference.

## Live web demo

[![Live demo: carry and tilt on a side-weighted bottle](docs/media/web_demo.png)](https://task-aware-probing.neswk.workers.dev)

**[task-aware-probing.neswk.workers.dev](https://task-aware-probing.neswk.workers.dev)**. In the screenshot, the arm is carrying a side-weighted bottle. It spent its probes on the hidden weight's position and left mass uncertain, because the carry task barely depends on mass. The histograms are the belief's weights over the 1,000 library bottles, with the orange line or cross at the true value. The bars under *Decisions* are each probe's net value: predicted gain in success minus 0.08 × its cost. The robot runs the highest bar if it is positive, and otherwise acts.

`web/` is a static page that runs the probing loop live in the browser:

- **Physics.** [`@mujoco/mujoco`](https://www.npmjs.com/package/@mujoco/mujoco) 3.17.0 (DeepMind's WebAssembly build, the same MuJoCo version as the Python code) loads the bottle scene compiled from `probing/sim/scene.py`. The CAD meshes are drawn with three.js but dropped from the physics model: they never collide here and every body has an explicit inertial, so the dynamics are unchanged.
- **Controllers, probes and tasks** (`web/js/sim.js`) are a line-by-line port of `probing/sim/`. **Belief, VOI selection and planning** (`web/js/decide.js`) port `probing/belief/particle.py`, `probing/selection.py` and `probing/planner.py`. They run over a 1,000-bottle property library exported as float32 tables.
- **Parity test** (`cd web && bun install && bun test/parity.mjs`). With Python's exact inertial frame, the lift and tilt probes match the Python simulator to rounding. Pushes and tasks are chaotic at floating-point level: a 1e-12 m shift in the centre of mass changes push features by tens of percent, even in Python alone. So for those the test compares noisy 24-run ensembles against `scripts/web/reference_stats.py`. All probe features and task success rates agree within noise.

Rebuild the web assets:

```bash
.venv/bin/python scripts/build_library.py --shapes bottle --n 1000 --split train --workers 16 --out results/libraries/bottle_train.npz
pip install fast-simplification numpy-stl   # separate env is fine; only needed for mesh simplification
python scripts/web/decimate_meshes.py assets/so101/assets /tmp/so101_lo
.venv/bin/python scripts/web/export_scene.py /tmp/so101_lo web/assets --check-json web/test/reference_check.json
.venv/bin/python scripts/web/export_library.py results/libraries/bottle_train.npz web/assets
.venv/bin/python scripts/web/reference_stats.py web/test/reference_stats.json
bunx wrangler deploy                         # Cloudflare Workers static assets (wrangler.jsonc)
```

Demo videos: `.venv/bin/python scripts/render_demo.py --library results/libraries/bottle_train.npz --out results/demo`.

## Tech stack

Python 3.10, MuJoCo 3.17, MuJoCo Warp / NVIDIA Warp (optional GPU backend), NumPy, SciPy, PyTorch, pandas, matplotlib, pytest. Web demo: MuJoCo WebAssembly, three.js, plain ES modules, Cloudflare Workers.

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
web/            live browser demo (MuJoCo WASM port of the sim and decision stack)
scripts/web/    asset export and Python reference statistics for the web demo
docs/media/     demo videos and GIFs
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

The SO-101 MJCF model and meshes in `assets/so101/` come from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`Simulation/SO101/`) and are distributed under that project's Apache License 2.0; see [`assets/so101/SOURCE.md`](assets/so101/SOURCE.md). Simulation uses [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp). The web demo loads the MuJoCo WebAssembly bindings (Apache-2.0) and [three.js](https://threejs.org) (MIT) from jsDelivr.

## License

The code in this repository is released under the [MIT License](LICENSE). The bundled SO-101 assets keep their original Apache-2.0 license.
