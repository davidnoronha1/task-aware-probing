# Results log

Running notes on experiments, newest first. Raw outputs live in `$DATA_ROOT/results/` (not tracked).

## 2026-11-25 — Validation sweep, particle filter, stored readings (`val_pf_library`)

Setup:
- Belief = `train.npz` (2048 objects per shape), restricted to the visible shape.
- Truth = `val.npz` (300 objects per shape, 3 seeds; 194,400 episodes in 24 min).
- Observations and success come from the stored readings and success tables, not live simulation.

Best success per method:

| Task | No probing | Probe everything (cost 3.5) | Task-aware | Information gain | Stored oracle |
| --- | --- | --- | --- | --- | --- |
| Lift and place | 49.6% | 79.9% | 80.6% (cost 2.9) / 78.8% (cost 2.0) | 80.0% (cost 3.4) / 74.7% (cost 1.9) | 94.4% |
| Push to target | 58.6% | 76.6% | 76.9% (cost 2.6) / 74.6% (cost 1.1) | 76.7% (cost 3.2) / 72.0% (cost 0.7) | 94.6% |
| Carry and tilt | 49.0% | 64.8% | 67.8% (cost 3.0) / 65.0% (cost 1.6) | 67.1% (cost 3.3) / 63.8% (cost 1.9) | 97.3% |

- At matched mid-range cost, task-aware leads by about 4 points on lift and place, and by about 1–2 points elsewhere. Most differences sit inside the confidence intervals.
- At high budgets all methods converge, because every probe gets used anyway.
- Two-step lookahead adds little.

### Why the oracle looks so far ahead

**The stored oracle is inflated by about 5–10 points.** It takes the max over up to 60 actions of 2-run success estimates and is scored on those same runs, so it benefits from lucky runs.

A fair ceiling: plan with the true θ, averaging the success tables of the k nearest belief objects.

| Shape | Lift and place | Push to target | Carry and tilt |
| --- | --- | --- | --- |
| Box | 99% | 92% | 92% |
| Bottle | 87% | 77% | 96% |
| Tall box | 82–84% | 86% | 83% |

(k = 20, or 5 where better.)

**The remaining gap is real.** Carry and tilt is about 68% against a fair ceiling of about 90%. The probes don't pin down CoM x well enough on the bottle and tall box: the tilt reduces CoM x variance by only about 20% on those shapes, against 84% on the box. Candidates:
- a stronger or longer tilt probe;
- a dedicated CoM probe;
- a finer carry action grid.

**Action:** final evaluations execute in live simulation (`--execute sim`), so every method, the oracle included, is scored on fresh runs.

## 2026-11-25 — Synthetic library (`results/synthetic_n4096`)

Task-aware matches the best success of the other methods at about half the probe cost on lift and on carry. On push, information gain catches up once its λ is tuned. With a 256-sample belief, the multi-probe methods were unfairly penalised, so use at least 2048 samples.
