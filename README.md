# Task-Aware Physical Probing

A simulated SO-101 arm decides whether to probe an unfamiliar object, which probe to use and when to stop, based on how much each probe is expected to improve success on its *current* task (lift, push, or carry-and-tilt).

- GPU evaluation and CPU replication: [technical report](REPORT.md), [results log](RESULTS.md)

## Layout
- `probing/sim` — MuJoCo SO-101 scene, servo-like sensors, controller, probes, tasks
- `probing/library` — offline property library (precomputed probe features and task success)
- `probing/belief` — particle filter and GRU-ensemble beliefs
- `probing/planner.py`, `probing/selection.py`, `probing/episode.py` — planning, probe selection, episodes
- `probing/gap` + `configs/reality_gap.yaml` — reality-gap evaluation world
- `scripts/` — library building, ladders, GRU training, checks; `tests/` — pytest suite

## Quick start
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/build_library.py --shapes box --n 200 --split train --out results/libraries/train.npz
```
Raw results and libraries are stored locally. The repository includes the report figures.
