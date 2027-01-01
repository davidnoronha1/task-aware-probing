# Results log

Running notes on experiments, newest first. Raw outputs live in `$DATA_ROOT/results/` (not tracked).

**Reading the tables.** Unless a table says otherwise:
- numbers are task success in percent, and higher is better;
- a number in brackets after a success value is the mean probe cost per episode (all four probes cost 3.5), and lower is cheaper;
- Δ and "task-aware minus information gain" are in percentage points at matched cost, and positive favours task-aware;
- ranges in [ ] or ( ) are 95% bootstrap intervals, and bold marks an interval that excludes zero or, where no interval is given, the value the text discusses;
- *fixed* or *probe everything* runs all four probes; the *oracle* knows the true hidden properties, plans with nominal-physics success tables, and is a reference rather than a competing method;
- *PF* is the particle-filter belief, *GRU* the learned belief, and *gap N%* the reality-gap world at level N.

## 2026-11-27 — G5: GPU rerun with 8-trial tables

The MuJoCo Warp rerun used six noisy probe runs per library feature mean and eight task trials per action (up from two). The GRU was retrained on 60,000 GPU histories. The four primary runs each used the same 1,500 test objects as the CPU study, three tasks, 16 policies and episode seed 0. The four held-out ladders also finished. Outputs, including both stopping-rule runs, are under `$DATA_ROOT/results/g5/`.

**Library check.** The CPU and GPU test tables contain identical objects, and their mean success differs by at most 0.4 percentage points per shape and task. Per-action success correlations range from 0.94 to 0.96, except for bottle push (0.72). Mean maximum tabulated success falls by 7.2 points for bottle push and by up to 3.1 points for tall-box tasks. Increasing the number of trials reduces the upward selection bias in these maxima, and this comparison also changes the simulation backend.

### RQ1 — Success at matched probe cost

Task-aware minus information gain in percentage points, with paired 95% bootstrap CIs over objects (300 resamples). The cost range is shared by the two selectors within each cell. Bold indicates a CI above zero.

| Belief and world | Lift | Push | Carry | CPU lift / push / carry |
| --- | --- | --- | --- | --- |
| PF, nominal | **+2.8 [1.9, 3.6]** | **+1.7 [0.8, 2.6]** | +0.6 [−0.4, 1.4] | +3.2 / +0.9 / +0.8 |
| GRU, nominal | **+2.0 [1.3, 2.8]** | **+1.8 [0.9, 2.6]** | **+3.1 [2.3, 3.9]** | +2.7 / +1.1 / +2.5 |
| PF, gap 30% | **+3.0 [2.0, 4.2]** | **+1.8 [0.8, 2.9]** | −0.5 [−1.7, 0.7] | +1.7 / +1.7 / +0.3 |
| GRU, gap 30% | **+2.0 [1.1, 3.0]** | **+2.4 [1.4, 3.3]** | **+1.2 [0.01, 2.4]** | +2.7 / +1.8 / +0.6 |

Ten of twelve GPU intervals clear zero, including the borderline GRU gap carry result (95% CI [0.1, 2.4] with 5,000 resamples). The median point estimate is +1.9 points. These intervals quantify test-object uncertainty for the saved runs.

**Baselines.** Success percentages are in lift / push / carry order.

| Belief and world | No probing | All probes | Nominal-physics oracle |
| --- | --- | --- | --- |
| PF, nominal | 49.0 / 54.8 / 46.8 | 83.7 / 78.4 / 71.0 | 90.3 / 84.0 / 89.9 |
| GRU, nominal | 49.1 / 55.5 / 46.7 | 86.8 / 83.1 / 76.0 | 90.5 / 84.3 / 89.9 |
| PF, gap 30% | 47.7 / 51.7 / 44.1 | 77.3 / 71.3 / 58.8 | 83.3 / 56.9 / 82.2 |
| GRU, gap 30% | 48.1 / 50.8 / 44.1 | 81.5 / 73.9 / 59.3 | 82.8 / 56.5 / 82.2 |

The oracle knows the true properties and chooses an action using nominal-physics tables. It is 7–11 points stronger in the gap than its CPU counterpart. In the GPU gap runs, all-probe success exceeds the oracle on push (GRU 73.9% vs. 56.5%). On lift the GRU and oracle are close (81.5% vs. 82.8%).

### RQ2 — Probe choice on the same objects

At λ = 0.08 for task-aware and λ = 0.8 for information gain, the fraction of objects receiving different probe sets across tasks is 97% vs. 60% for nominal PF, 94% vs. 78% for nominal GRU, and 95% vs. 79% for gap GRU. CPU ranges were 96–97% and 60–74%, respectively.

### RQ3 — Stopping rule and VOI calibration

Nominal PF, 900 objects × three tasks, 16 lookahead samples and eight paired task executions per branch. Values are percentage points with 95% CIs clustered by object and task. The stop rows branch to the remaining probe with the highest predicted net value.

*Continue* scores the probe the rule chose and *Stop* the best remaining probe it declined. A good stopping rule has realized net above zero for Continue and below zero for Stop.

| λ | Decision | n | Predicted gain | Realized gain [95% CI] | Realized net [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.08 | Continue | 4,876 | 22.1 | +15.8 [14.8, 16.9] | **+8.6 [7.6, 9.6]** |
| 0.08 | Stop | 2,506 | 1.5 | −0.5 [−1.2, 0.1] | **−4.8 [−5.5, −4.1]** |
| 0.3 | Continue | 1,880 | 27.2 | +22.8 [20.8, 24.8] | **+5.0 [3.1, 7.1]** |
| 0.3 | Stop | 2,691 | 8.2 | +6.3 [5.1, 7.5] | **−9.9 [−11.1, −8.7]** |

For continued probes, the realized-to-predicted gain ratio rose from 66% to 72% at λ = 0.08 and from 79% to 84% at λ = 0.3. At λ = 0.08, a mean predicted gain of 7.2 points still yields 3.6 points in live simulation. The residual error calls into question the CPU entry's explanation that two-trial tables were the main cause. The backend changed alongside trial count, so the rerun cannot isolate their contributions. Fixed support, finite lookahead sampling and potential PF overconfidence remain hypotheses.

### RQ4 — Simulating a library for each unseen shape

The fallback PF pools the three training shapes. The shape-specific PF uses an independently sampled nominal library of 2,048 objects for each visible new shape. Evaluation uses the same objects and seeds under both approaches. Mild combines 300 medium boxes and 300 short bottles. Wide uses 500 wide boxes.

| Shapes | Task | No probing, fallback → shape-specific | All probes, fallback → shape-specific | All-probes gain [95% paired CI], pp | Oracle, fallback → shape-specific |
| --- | --- | --- | --- | --- | --- |
| Mild | Lift | 35.0 → 38.7 | 64.7 → 79.5 | +14.8 [10.8, 18.8] | 89.8 → 90.5 |
| Mild | Push | 23.5 → 53.0 | 37.8 → 76.0 | +38.2 [33.3, 42.7] | 80.0 → 80.2 |
| Mild | Carry | 35.7 → 39.7 | 40.5 → 58.3 | +17.8 [13.2, 22.8] | 88.2 → 88.3 |
| Wide | Lift | 34.4 → 45.0 | 60.2 → 79.0 | +18.8 [12.8, 24.6] | 98.0 → 98.0 |
| Wide | Push | 47.8 → 65.0 | 53.4 → 94.4 | +41.0 [36.6, 45.4] | 94.4 → 94.4 |
| Wide | Carry | 21.4 → 25.2 | 36.2 → 40.0 | +3.8 [−1.2, 8.8] | 88.6 → 88.6 |

Baseline values are success percentages. The all-probes CIs use 2,000 paired bootstrap resamples within each shape group and task. The oracle is scored in each run, so small changes in live execution can appear even though its nominal truth library is shared. With the new library, push is near the oracle for mild shapes and matches it on the wide box. Wide-box carry remains 48.6 points below the oracle with all probes.

| Support and shapes | Lift | Push | Carry |
| --- | --- | --- | --- |
| Fallback, mild | +3.4 [1.3, 5.3] | +4.8 [2.8, 6.9] | +2.4 [0.6, 4.0] |
| Shape-specific, mild | +2.9 [1.5, 4.2] | +2.7 [1.6, 4.0] | +0.9 [−1.0, 2.7] |
| Fallback, wide | +10.4 [8.8, 12.1] | −4.5 [−6.4, −2.8] | +2.4 [1.0, 4.1] |
| Shape-specific, wide | +1.2 [−0.4, 2.9] | −0.1 [−0.9, 0.9] | −0.8 [−2.2, 0.7] |

The second table gives task-aware minus information gain at matched cost within each support condition. For example, the wide-box push comparison is over costs 0–2.86 with fallback and 0–0.93 with shape-specific support. The all-probes table holds probe cost fixed when comparing support conditions.

## 2026-11-26 — Seed robustness of the matched-cost result (`$DATA_ROOT/results/seeds/`)

Setup:
- **PF:** two more episode seeds (new sensor, reset and execution noise on the same 1500 test objects) in the nominal and gap-30% worlds.
- **GRU:** two independently retrained GRU ensembles (training seeds 1 and 2) in the nominal world, run with the same episodes as the final run.

Each cell is task-aware minus information gain at matched cost, in points, for runs (seed 0 / 1 / 2); the last column is the mean. Bold marks a paired-bootstrap CI that excludes 0.

| Condition | Task | Δ by run | Mean |
| --- | --- | --- | --- |
| PF, nominal | Lift | **3.2 / 3.5 / 2.2** | 3.0 |
| PF, nominal | Push | 0.9 / **1.1 / 1.9** | 1.3 |
| PF, nominal | Carry | 0.8 / 0.9 / **1.9** | 1.2 |
| PF, gap 30% | Lift | **1.7 / 2.0 / 2.8** | 2.2 |
| PF, gap 30% | Push | **1.7 / 1.9** / 0.6 | 1.4 |
| PF, gap 30% | Carry | 0.3 / 0.8 / 0.3 | 0.5 |
| GRU, nominal (model seeds) | Lift | **2.7 / 1.7 / 1.9** | 2.1 |
| GRU, nominal (model seeds) | Push | **1.1 / 2.5 / 1.7** | 1.8 |
| GRU, nominal (model seeds) | Carry | **2.5 / 2.6 / 2.6** | 2.6 |

- **The sign is stable:** task-aware ≥ information gain in all 27 runs, and significantly better in 21.
- **Run-to-run spread is about ±1 point,** comparable to the per-run CI.
- **The weakest case is carry in the PF gap world** (+0.5 on average), never significant.
- **The GRU result does not depend on one lucky training run.**

## 2026-11-26 — RQ3: stopping rule and VOI calibration (`scripts/stopping_check.py`, `$DATA_ROOT/results/rq3/`)

Setup (`scripts/stopping_check.py`):
- PF belief, nominal world, task-aware selection.
- 900 test objects × 3 tasks.
- At *every* decision point the world is branched: act now, or run each available probe once in live simulation, update and then act.
- Each branch executes the task 8 times with shared seeds.
- The realized gain of a probe is the change in measured success. Its net value subtracts λ × cost.

![VOI calibration](results/figures_final/voi_calibration_0.08.png)

*CPU run with two-trial success tables. Predicted gain of one more probe (x) against the gain measured by running it and then acting (y), both in points, binned by predicted gain over every available probe at every decision. The dashed diagonal is perfect calibration; closer is better, and points below it are over-optimistic. Error bars are 95% bootstrap intervals resampled by object and task. The G5 version is in [REPORT.md](REPORT.md#rq3--stopping-rule-calibration).*

| λ | Decision | n | Predicted gain | Realized gain (95% CI) | Realized net of λ·cost |
| --- | --- | --- | --- | --- | --- |
| 0.08 | Continue: the chosen probe | 5026 | 22.2 | +14.7 (13.7–15.7) | **+7.4** (6.4–8.4) |
| 0.08 | Stop: best remaining probe instead | 2493 | 1.5 | −0.4 (−1.1–0.4) | **−4.7** (−5.5 to −4.0) |
| 0.3 | Continue: the chosen probe | 1897 | 27.9 | +22.1 (20.1–24.1) | **+4.1** (2.1–6.0) |
| 0.3 | Stop: best remaining probe instead | 2692 | 8.1 | +6.6 (5.4–7.7) | **−9.7** (−10.9 to −8.5) |

**Stopping decisions are right on average:**
- When the rule stops, one more probe would have cost more than it gained, at both λ and for every task.
- At λ = 0.08 there is nothing left to gain (−0.4 points).
- When the rule continues, the chosen probe pays for itself (+4 to +7 points net).
- The marginal cases are carry and lift at λ = 0.3, where the net gain's CI includes 0.

**The VOI estimate is monotone but over-optimistic:**
- Probes predicted to add more do add more.
- Realized gains are about 50–80% of predicted for predicted gains above 2 points. Tilt is the most over-valued at stop decisions.
- Likely cause: the belief's success tables come from 2 noisy runs per action. The planner's *expected* success therefore carries a winner's-curse bias, and the predicted gain from a sharper posterior inherits it.
- The bias makes the rule probe somewhat too eagerly at low λ, not too little.
- Refitting the tables with more runs, or a shrinkage estimate of success, would be the fix.

This check is myopic, like the rule itself: it scores one extra probe followed by acting, not an optimal continuation.

The full per-bin and per-task tables come from `scripts/stopping_report.py <decisions jsonl>`.

## 2026-11-26 — Cost to reach near-full-probing success (final runs)

Target: all-probes success − 2 points. Each entry is the interpolated mean cost for task-aware / information gain; lower is better. These are point estimates with no CI.

| Condition | Lift | Push | Carry |
| --- | --- | --- | --- |
| PF, nominal | 1.54 / 2.09 | 0.79 / 1.31 | 1.34 / 1.76 |
| GRU, nominal | 1.33 / 1.88 | 1.36 / 1.48 | 2.03 / 2.54 |
| PF, gap 30% | 2.02 / 2.67 | 0.52 / 1.45 | 1.02 / 1.76 |
| GRU, gap 30% | 2.13 / 3.47 | 1.45 / 2.49 | 2.92 / 3.47 |

Task-aware needs 8–64% less cost (median 29%). Probing everything costs 3.5.

## 2026-11-26 — RQ2: probe choice depends on the task (final runs, `scripts/probe_choice.py`)

Setup:
- Same 1500 test objects for every task.
- Task-aware at λ = 0.08 and information gain at λ = 0.8. These sit at similar mean cost.
- Each cell is the % of episodes that ran the probe, in lift / push / carry order. There is no better direction; the question is whether the mix changes with the task.
- Figure: `results/figures_final/probe_choice.png`.

| Condition | Selector | Task | small_lift | centre_push | offcentre_push | tilt | Mean probes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PF, nominal | task-aware | lift / push / carry | 5 / 3 / 5 | 28 / 78 / 54 | 20 / 61 / 56 | **97 / 37 / 85** | 1.57 / 1.95 / 2.23 |
| PF, nominal | info gain | lift / push / carry | 0 / 1 / 1 | 82 / 81 / 84 | 67 / 69 / 69 | 90 / 90 / 90 | 2.74 / 2.73 / 2.80 |
| GRU, nominal | task-aware | lift / push / carry | **77 / 65 / 54** | 19 / 57 / 37 | 9 / 26 / 25 | 33 / 21 / 55 | 1.49 / 1.81 / 1.86 |
| GRU, nominal | info gain | lift / push / carry | 41 / 40 / 42 | 87 / 87 / 88 | 13 / 14 / 13 | 65 / 66 / 64 | 2.10 / 2.11 / 2.12 |
| GRU, gap 30% | task-aware | lift / push / carry | 77 / 66 / 54 | 17 / 60 / 38 | 7 / 27 / 24 | 29 / 23 / 55 | 1.41 / 1.92 / 1.90 |
| GRU, gap 30% | info gain | lift / push / carry | 42 / 40 / 43 | 87 / 87 / 86 | 15 / 15 / 15 | 65 / 66 / 64 | 2.16 / 2.17 / 2.17 |

**Same object, different probe set across the three tasks:**

| Condition | Task-aware | Info gain |
| --- | --- | --- |
| PF, nominal | 97% | 60% |
| GRU, nominal | 96% | 74% |
| GRU, gap 30% | 96% | 74% |

Information gain ignores the task, so its rate is the floor from noisy readings alone.

- **Task-aware selection adapts the probes to the task; information gain does not.** Information gain's probe mix is identical across tasks to within about 2 points.
- **Push needs the pushes; lift and carry need the mass and CoM probes.** Task-aware uses centre and off-centre push most for push. For lift it uses tilt (PF) or small lift (GRU), and for carry it uses tilt.
- **Task-aware also probes less:** 1.4–2.2 probes against 2.1–2.8 for information gain.
- **The preferred mass/CoM probe depends on the belief.** The PF relies on tilt; the GRU relies on small lift. The GRU reads the raw small-lift load trace, which carries mass and CoM information that the PF's three hand-picked features lose.

## 2026-11-25 — FINAL: full-size runs with robust options (`results/final/`)

Setup:
- Test set of 1500 objects (held-out sets: 600 mild, 500 wide).
- Live simulation; `--robust` on: PF outlier rejection, GRU-native lookahead.
- λ grid: task-aware {0.01, …, 0.6}, information gain {0.1, …, 6.4}.
- 384k episodes in total.
- Figure: `scripts/make_figures.py --results $DATA_ROOT/results/final`.

**Headline comparison: task-aware vs information gain at matched cost** (`scripts/matched_cost.py`):
- Each method's success-vs-cost curve, with no probing at cost 0, is interpolated.
- The table gives each curve's mean success over the shared cost range [0, min of the two methods' max cost].
- CIs come from a paired bootstrap over test objects (300 resamples).

| Condition | Task | Task-aware | Information gain | Δ (points) | 95% CI |
| --- | --- | --- | --- | --- | --- |
| PF, nominal | Lift and place | 74.0 | 70.8 | **+3.2** | 2.2–4.1 |
| PF, nominal | Push to target | 74.3 | 73.4 | +0.9 | −0.1–1.7 |
| PF, nominal | Carry and tilt | 65.9 | 65.1 | +0.8 | −0.1–1.8 |
| GRU, nominal | Lift and place | 75.9 | 73.1 | **+2.7** | 2.0–3.6 |
| GRU, nominal | Push to target | 75.0 | 73.9 | **+1.1** | 0.3–1.9 |
| GRU, nominal | Carry and tilt | 68.7 | 66.2 | **+2.5** | 1.4–3.3 |
| PF, gap 30% | Lift and place | 64.0 | 62.3 | **+1.7** | 0.5–2.7 |
| PF, gap 30% | Push to target | 66.6 | 64.9 | **+1.7** | 0.9–2.6 |
| PF, gap 30% | Carry and tilt | 55.1 | 54.8 | +0.3 | −0.8–1.4 |
| GRU, gap 30% | Lift and place | 72.4 | 69.6 | **+2.7** | 1.9–3.7 |
| GRU, gap 30% | Push to target | 68.5 | 66.6 | **+1.8** | 0.9–2.7 |
| GRU, gap 30% | Carry and tilt | 57.8 | 57.2 | +0.6 | −0.4–1.7 |
| PF, held-out mild | Lift and place | 53.9 | 51.9 | **+2.1** | 0.2–3.8 |
| PF, held-out mild | Push to target | 33.6 | 30.5 | **+3.1** | 1.8–4.6 |
| PF, held-out mild | Carry and tilt | 39.0 | 37.2 | +1.8 | −0.0–3.8 |
| PF, held-out wide | Lift and place | 54.0 | 43.8 | **+10.2** | 8.2–12.5 |
| PF, held-out wide | Push to target | 38.0 | 44.1 | **−6.1** | −8.0 to −4.4 |
| PF, held-out wide | Carry and tilt | 35.1 | 32.1 | **+3.0** | 1.4–4.5 |

Conclusions:
- **Task-aware ≥ information gain in 17 of 18 cells.** 12 are significant (CI excludes 0) and 5 are ties within the CI. The one significant loss is wide-box push, where probes misbehave and the belief support does not cover the shape.
- **The effect is modest:** typically +1 to +3 points of curve-average success. It is consistently largest on lift and place.
- **The earlier +9.6-point GRU lift result was inflated.** It came from the PF-feature lookahead, which handicapped information gain. With GRU-native lookahead the gap is +2.7 points.
- **Learned belief > explicit.** GRU with all probes reaches 84.9 / 80.1 / 76.5 against PF's 83.5 / 77.2 / 70.5 (lift / push / carry), nominal world.
- **Reality gap 30%:** the nominal-physics oracle falls to 74.8 / 46.0 / 73.7. Probing with GRU and all probes reaches 81.6 / 73.6 / 65.2, beating the mismatched oracle on lift and push.
- **Unfamiliar shapes remain the main limitation.** On the mild held-out shapes, success is 33–65%, against an oracle of 68–80%.

## 2026-11-25 — Sensor-noise sweep, PF, nominal physics (`v2/test_pf_sim_noise_*`)

Setup:
- All sensor noise stds (joint position, load, object position, object yaw) are scaled by 0.5×, 2× or 4×.
- The belief library's probe features and sigma are re-estimated at each noise level (`$DATA_ROOT/libraries_noise/`).
- Test set of 1500 objects, live simulation.

| Noise | No probing (lift / push / carry) | Probe everything | Oracle | Task-aware vs information gain at matched cost, lift and place |
| --- | --- | --- | --- | --- |
| 0.5× | 49.5 / 54.5 / 47.2 | 83.7 / 75.1 / 71.5 | 84.9 / 78.2 / 85.9 | 82.9 (1.37) vs 81.2 (1.55) |
| 1× | 48.8 / 55.7 / 47.5 | 83.8 / 77.6 / 70.7 | 83.3 / 76.3 / 81.3 | 84.1 (1.78) vs 79.4 (1.68) |
| 2× | 48.6 / 55.0 / 45.6 | 78.1 / 75.2 / 64.2 | 78.5 / 72.8 / 72.9 | 77.5 (1.77) vs 70.3 (1.36) · 75.4 (2.18) |
| 4× | 44.0 / 51.9 / 42.7 | 62.4 / 69.3 / 51.9 | 65.5 / 63.1 / 57.3 | 60.9 (1.58) vs 57.8 (1.49) |

- **Noise hurts the oracle too.** Object-pose noise degrades task *execution*, not only inference.
- **Noise also degrades the probes themselves.** At 2×, tilt within-object noise rises 9–30×, not 2×: pose error spoils the grasp, so the probe itself misbehaves.
- **Probing still helps at 4× noise,** by 10–20 points over no probing.
- **Task-aware ≥ information gain at matched cost at every level.** The margin is clearest on lift and place (+3 to +7 points). Push and carry are about equal, within about 1–2 points.

## 2026-11-25 — Robust options (`$DATA_ROOT/results/robust/`)

Two new options, both off by default:

- **PF outlier rejection (`--robust`).** If a reading falls outside the predictive noise ellipsoid of every appreciably weighted particle, the belief is left unchanged.
- **GRU-native lookahead (`--belief gru --robust --gru-histories <sim_train.npz>`).** Lookahead samples training objects from the current GRU belief, appends their *recorded* raw probe sequences to the history, and scores the resulting GRU posteriors. It replaces the PF-feature lookahead, which undervalued `small_lift` under the gap (chosen on 5% of objects, against 65% with native lookahead).

Success before → after enabling the options; each figure averages the three tasks, 300 paired objects per condition:

| Belief and selector | Nominal | Gap 30% | Held-out mild | Held-out wide |
| --- | --- | --- | --- | --- |
| PF task-aware | 77.4 → 77.6 | 66.1 → 65.8 | 40.9 → 43.3 | 28.4 → **55.1** |
| PF info gain | 76.3 → 76.0 | 65.0 → 65.2 | 39.8 → 42.8 | 25.3 → **58.1** |
| PF fixed | 76.9 → 77.0 | 66.6 → 66.9 | 43.7 → 45.6 | 23.6 → 45.4 |
| GRU task-aware | 80.1 → 81.1 | 65.0 → **70.4** | 48.4 → 45.9 | 51.1 → 43.9 |
| GRU info gain | 79.8 → 82.0 | 63.9 → **70.4** | 47.4 → 45.2 | 49.3 → 47.1 |
| GRU fixed | 82.0 | 72.8 | 45.4 | 44.1 |

- On GRU gap-world carry, task-aware rose from 49.3% to 61.0% at lower cost (paired CI of the gain: +6.7 to +16.7 points).
- On wide-box push, PF outlier rejection lifted fixed probing from 11% to 50%.
- **Limitation:** for unseen geometry, native GRU lookahead *hurts* the adaptive selectors.
- **Next:** rerun the full 1500-object ladders with the robust options for final numbers.

## 2026-11-25 — v2: GRU belief, held-out shapes (`v2/test_gru_sim_nominal`, `v2/heldout_*`)

**GRU ensemble trained on simulator data** (`$DATA_ROOT/gru/sim_v1`):
- 60k histories, 73 s on GPU.
- Test RMSE after 4 probes: mass 21 g, friction 0.062, CoM x 8 mm, CoM y 5 mm.
- Calibration: 50% interval coverage 0.60, 90% coverage 0.95–0.99, i.e. slightly underconfident.
- Linear probe on the hidden state, R² after 4 probes: 0.97 (mass), 0.92 (friction), 0.82 (CoM x), 0.72 (CoM y).

**Nominal test set, GRU belief against particle filter** (success %, mean probe cost in brackets):

| Task | Probe everything, PF | Probe everything, GRU | GRU + task-aware | GRU + information gain | Oracle |
| --- | --- | --- | --- | --- | --- |
| Lift and place | 83.8 | **84.9** | 84.9 (1.95) | 75.3 (1.96) | 83.3 |
| Push to target | 77.6 | **80.1** | 78.6 (1.89) | 77.7 (1.98) | 76.3 |
| Carry and tilt | 70.7 | **76.5** | 72.7 (2.48) · 75.6 (3.02) | 68.5 (2.88) | 81.3 |

- **The learned belief beats the explicit particle filter,** by the most on carry (+5.8 points). It reads the raw sequences, not three hand-picked features per probe.
- **With the GRU, task-aware beats information gain by more at matched cost:** +9.6 points on lift, +4 points on carry at lower cost, +1 point on push.
- **Caveat:** for the GRU belief, the lookahead inside probe selection still uses the particle-filter predictive update on the GRU's weights. This hybrid must be stated.

**Held-out shapes** (nominal world; the belief covers all training shapes):

| Shape | Belief | Lift / push / carry | No probing | Oracle |
| --- | --- | --- | --- | --- |
| Medium box (mild) | PF, task-aware @0.08 | 72.7 / 30.3 / 40.3 | 39.0 / 39.0 / 23.3 | 85.7 / 87.7 / 67.7 |
| Medium box (mild) | GRU, task-aware @0.04 | **81.3 / 62.0 / 55.7** | | |
| Short bottle (mild) | PF / GRU | ≈ 48–50 / 7–35 / 30–38 | 33.3 / 11.0 / 47.3 | 73.3 / 49.0 / 89.0 |
| Wide box (hard) | PF, task-aware | 54 / 8 / 27 | 35 / 48 / 23 | 92 / 90 / 77 |

- **The GRU transfers much better to a mildly new shape.** On the medium box it gets within 4–25 points of the oracle; the PF is far off on push and carry.
- **Where the probes physically misbehave, both beliefs fail.** On the short bottle, tilt noise is 20–50× that of the training shapes. On the wide box, the grasp probes misbehave. Probing can then be worse than not probing (wide-box push: 8% against 48%).
- A likelihood-outlier check that falls back to the prior would be the natural fix. Not yet done.

**Information-gain low-cost end** (λ 3.2 / 6.4): cost 0.43 gives 61.5 / 71.2 / 60.0; cost 0.16 gives 55.9 / 66.3 / 54.7 (lift / push / carry).

## 2026-11-25 — v2: improved tilt probe + per-shape sigma; nominal world and gap sweep (`v2/test_pf_sim_*`)

Setup:
- Particle-filter belief over `train.npz`, restricted to the visible shape. Sigma is now re-estimated per shape.
- Truth = `test.npz` (1500 objects). Probes and task execution run in live simulation, in the named world.
- 58,500 episodes per world, about 8 min each.

Success, with mean probe cost in brackets:

| World | Task | No probing | Probe everything | Task-aware (selected) | Information gain (selected) | Nominal-physics oracle |
| --- | --- | --- | --- | --- | --- | --- |
| Nominal | Lift and place | 48.8 | 83.8 | **84.1 (1.78)** · 84.4 (2.00) | 79.4 (1.68) · 82.5 (2.26) | 83.3 |
| Nominal | Push to target | 55.7 | 77.6 | 77.1 (1.36) · 75.4 (0.80) | 76.9 (1.68) | 76.3 |
| Nominal | Carry and tilt | 47.5 | 70.7 | 70.3 (2.02) · 72.0 (2.87) | 70.6 (2.29) · 71.4 (2.79) | 81.3 |
| Gap 10% | Lift / push / carry | 48.9 / 52.5 / 45.4 | 81.9 / 75.1 / 67.5 | 82.1 (1.94) / 73.9 (1.34) / 69.9 (2.00) | 81.2 (2.23) / 74.1 (1.67) / 68.0 (2.25) | 81.1 / 66.1 / 80.3 |
| Gap 20% | Lift / push / carry | 49.1 / 52.2 / 45.0 | 80.1 / 72.3 / 65.3 | 80.3 (1.89) / 72.5 (1.30) / 64.5 (1.97) | 77.9 (2.21) / 71.8 (1.64) / 64.0 (2.21) | 77.1 / 54.9 / 77.1 |
| Gap 30% | Lift / push / carry | 48.3 / 50.5 / 44.5 | 77.3 / 67.3 / 59.6 | 75.8 (1.84) / 69.1 (1.28) / 59.5 (2.30) | 74.3 (2.18) / 66.5 (1.59) / 58.5 (2.17) | 74.8 / 46.0 / 73.7 |

Takeaways:
- **The improved tilt probe and per-shape sigma help.** Carry and tilt rose from 67–70% to 71–72%. Probing now matches or beats the fresh-run oracle on lift and on push in the nominal world.
- **Task-aware against information gain at matched cost:**
  - lift and place: task-aware leads by about 3–5 points in the nominal world and 1.5–2.5 points under the gap;
  - push to target: about equal in the nominal world, task-aware leads by about 2.5 points at gap 30% and at lower cost;
  - carry and tilt: about equal.
  - With the better sigma, information gain is also more efficient, so the earlier nominal-world gap shrank.
  - Information gain's λ grid no longer reaches low costs (its minimum is now about 1.7). **Next:** extend it to 3.2 and 6.4 for full curves.
- **The gap world now degrades gracefully, and gap 30% passes the reality-gap check (the nominal-physics oracle must lose at least 10 points).**
  - The nominal-physics oracle loses 8.5 / 30.3 / 7.6 points on lift / push / carry. The 30.3-point push loss alone clears the ≥10-point threshold, so 30% is the level to report.
  - Probing methods lose only about 7–11 points.
  - On push, every probing method beats the nominal-physics oracle under the gap (69% against 46% at 30%). Probing in the actual world measures *effective* properties, which partly absorb the model mismatch. This is a nice result for RQ4.

## 2026-11-25 — Transfer runs, first attempt (`test_pf_sim_gap_half`, `test_pf_sim_gap_full`, `heldout_pf_sim_nominal`)

These runs used the old pooled-over-shapes sigma and the old tilt probe, so they are superseded. They are kept for the record.

**The gap world at levels 0.5 and 1.0 is too harsh.** It breaks the controller, not just the inference:

| Gap level | No-probe lift and place | Fixed lift and place | Oracle lift and place |
| --- | --- | --- | --- |
| 0.5 | 0.1% | 9% | 4% |

- Push and carry also collapse, to 20–40%, for every method.
- Probing cannot help when the task's execution itself fails.
- **Next:** sweep lower gap levels (0.1–0.3). The reality-gap check only asks for a ≥10-point loss for the nominal-physics oracle.

**On the held-out wide box, probing hurts.** Push to target scores 48% with no probing but about 6% with probing.

Cause:
- The grasp-based probes physically misbehave on the wide box. Small-lift and tilt within-object noise is about 20× the training shapes', and some features flip sign.
- The belief, which covers all training shapes, then latches onto objects of the wrong shape.

This is a real out-of-distribution failure. Before treating it as the result, either:
- choose a milder held-out shape that the probes can actually handle; or
- add a likelihood-outlier check that falls back to the prior.

**Other fixes made after these runs:**
- **Tilt probe:** pads now centred on the grasp. CoM-x variance reduction rose from about 20% to 88% on the bottle and tall box.
- **Per-shape sigma:** the pooled sigma was dominated by erratic shapes, e.g. off-centre-push yaw sigma 1.8 against feature values of about 0.2.

## 2026-11-25 — Test set, particle filter, live simulation, nominal world (`test_pf_sim_nominal`)

Setup:
- Belief = `train.npz`, restricted to the visible shape.
- Truth = `test.npz` (500 objects per shape).
- Probes **and** task execution run in live simulation, so every method, the oracle included, is scored on fresh runs. 58,500 episodes in 7.4 min.

| Task | No probing | Probe everything (cost 3.5) | Task-aware | Information gain | Oracle (fresh runs) |
| --- | --- | --- | --- | --- | --- |
| Lift and place | 48.8% | 81.6% | 82.1% (3.15) · 81.1% (2.47) · **80.0% (1.97)** | 81.3% (3.25) · 80.0% (2.71) · **73.9% (1.86)** | 83.3% |
| Push to target | 55.7% | 76.7% | 78.3% (2.56) · **77.9% (1.69)** · 75.9% (1.08) | 77.7% (3.27) · 77.1% (2.73) · **75.6% (1.85)** | 76.3% |
| Carry and tilt | 47.5% | 67.0% | 69.6% (3.07) · 67.7% (2.32) · **65.8% (1.59)** | 69.3% (3.27) · 67.6% (2.71) · **64.0% (1.83)** | 81.3% |

The number in brackets is the mean probe cost. Bold marks a pair at roughly matched cost.

- **Scored on fresh runs, the oracle is barely ahead of probing,** except on carry and tilt. Task outcomes are intrinsically noisy: reset and pose noise matter as much as the hidden properties. On push, probing even edges out the oracle, whose action was chosen from a 2-run success estimate.
- **Task-aware selection beats information gain at matched cost on every task.** Lift and place gains +6.1 points (cost about 1.9, CIs do not overlap); push gains +2.3 points at lower cost; carry and tilt gains +1.8 points at lower cost. At high budgets the methods converge.
- **Probe choice depends on the task (RQ2).** At λ = 0.08:
  - push to target almost never uses the tilt (43 of 3,000 probes);
  - lift and carry use it far more (994 and 565).

  Off-centre and centre pushes dominate overall, because they are cheap (cost 0.5) and informative about several properties at once.
- Two-step lookahead adds nothing significant.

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
