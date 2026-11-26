# Probe Only What the Task Needs: Task-Aware Physical Probing Under a Reality Gap

*Technical report draft (2026-11-26). Simulation only. Code: this repository. Full numbers: `RESULTS.md`.*

## Abstract

A robot handed an unfamiliar object must decide whether to probe it, which probe to use and when to stop, before doing a task whose success depends on hidden physics: mass, friction and centre of mass.

We study this with a simulated SO-101-class arm in MuJoCo that has only servo-level sensing: noisy joint encoders and coarse load readings, with no force/torque sensor.

**Setup:**
- A posterior over the hidden properties is kept on a fixed library of simulated objects. It is either an explicit particle filter or a learned GRU ensemble.
- Probes are chosen by their myopic value of information *for the current task*: the expected gain in task success minus λ × the probe's cost. Probing stops when no probe is worth its cost.
- We compare against task-agnostic information gain (the same loop, but the value is entropy reduction) and against no-probing, random, all-probes and oracle baselines.
- Testing uses 1500 held-out objects and three tasks on the same objects (lift-and-place, push-to-target, carry-with-tilt), with execution in live simulation.

**Findings:**
- **Task-aware ≥ information gain in 17 of 18 conditions.** Each comparison is of average success across the same probe-cost range. Task-aware is significantly better in 12 conditions, but the margin is modest (typically +1 to +3 points). The sign held in all 27 repeat runs (extra episode seeds, and retrained GRUs).
- **Task-aware reaches near-full-probing success with 8–64% less probing cost** (median 29%).
- **The chosen probes change with the task on the same object** (96–97% of objects, against a 60–74% noise floor for information gain).
- **The stopping rule makes the right call on average.** At stop decisions, one more probe would have lost 4.7–9.7 points net of its cost. The predicted VOI is monotone but about 1.3–2× too optimistic.
- **A learned belief beats the explicit one,** by 1–8 points.
- **In a mismatched "reality-gap" world, probing beats an oracle that knows the true properties but plans with nominal physics** on pushing (74% against 46%).
- **Unfamiliar shapes remain the main failure mode.**

## 1. Problem and research questions

**Hidden properties.** Each object has θ = (mass, friction, CoM x, CoM y), drawn uniformly over [0.05, 0.45] kg × [0.2, 1.0] × ±30 mm × ±15 mm. The shape is visible. The training shapes are a box, a bottle and a tall box.

**Episode.** The robot may run any of four scripted probes, then picks one open-loop action from a task's discrete action table:

| Probe | Cost | Reads | Mainly informative about |
| --- | --- | --- | --- |
| `small_lift`: grasp and raise 1–2 cm, hold | 1.0 | Servo loads, encoder sag | Mass, CoM |
| `centre_push`: impedance push at the face centre | 0.5 | Displacement, load, reaction | Friction, mass |
| `offcentre_push`: the same push at 0.8 × the half-width | 0.5 | Plus yaw | Friction, CoM y |
| `tilt`: grasp and tilt ±15° | 1.5 | Wrist load asymmetry | CoM x, mass |

Budget: at most 4 probes or a total cost of 4.

| Task | Action table | What makes it fail |
| --- | --- | --- |
| Lift and place | 60 (jaw torque × pickup acceleration × grasp offset) | Slip or drop under too little grip; too much lift or drag |
| Push to target (8 cm) | 60 (speed × duration × face offset) | Wrong distance from friction or mass; yaw error from CoM |
| Carry and tilt (30°) | 54 (grasp offset × tilt direction × jaw torque) | Rotational slip from a CoM offset or too weak a grip |

The action tables are designed so that cautious actions also fail. The right action depends on θ, so information has value.

**Research questions.**
1. **RQ1:** Does task-aware selection reach the same success as task-agnostic information gain with fewer or cheaper probes?
2. **RQ2:** Does the probe sequence change with the task on the same object?
3. **RQ3:** Is the stopping rule calibrated?
4. **RQ4:** Do the results hold under sensor noise, on held-out shapes, and in a reality-gap world?

## 2. Method

**Simulator** (`probing/sim/`):
- MuJoCo 3.17 with the SO-101 MJCF from TheRobotStudio.
- The object is a thin shell plus a hidden point weight. Friction and CoM are set per object.
- Sensing mimics Feetech servos: 4096-tick encoders with noise, low-passed and quantised load with noise, and a noisy object pose estimate (4 mm, 2°).
- Probes start from a canonical pose relative to the *estimated* object pose, so pose noise propagates into the probe readings.

**Property library** (`probing/library/`). A fixed support of simulated objects; each row holds:
- θ and the shape;
- per-probe features: 3 summaries per probe, the mean over 6 noisy runs;
- the per-object feature variance;
- per-action success: the mean of 2 noisy task runs.

There are four splits:

| Split | Objects |
| --- | --- |
| Train (belief support) | 2048 per shape |
| Validation | 300 per shape |
| Test | 500 per shape |
| Held-out shapes | Mild: medium box and short bottle, 300 each. Hard: wide box, 500 |

**Beliefs.** The shape is visible, so each belief covers only training objects of that shape. Unseen shapes fall back to all training shapes.

- **Particle filter.** Weights on the library support, with a diagonal Gaussian likelihood on probe features. The noise is pooled per shape from the stored variances. A robust variant leaves the belief unchanged when a reading lies outside the predictive ellipsoid of every non-negligible particle.
- **GRU ensemble.**
  - Five GRUs read the *raw* 64 × 12 servo sequences of each probe and output a Gaussian over θ.
  - They are trained on 60k simulated probe histories and mapped back onto library weights by wᵢ ∝ p(θᵢ).
  - At 4 probes the RMSE is 21 g for mass, 0.06 for friction and 8 / 5 mm for CoM x / y. 90% interval coverage is 0.95–0.99.

**Planner.** a* = argmaxₐ Σᵢ wᵢ sᵢ(a), the action with the highest expected success under the belief.

**Probe selection** (`probing/selection.py`):
- **Task-aware.** V(w) = maxₐ Σᵢ wᵢ sᵢ(a). For each probe p, draw M = 12 predicted outcomes from the belief and compute VOI(p) = E[V(w′)] − V(w). Pick argmaxₚ VOI(p) − λ C(p); act when no probe has a positive net value or the budget is spent.
  - Under the GRU belief, predicted outcomes are recorded raw sequences of training objects sampled from the belief ("native lookahead").
- **Information gain.** The same loop, but V(w) is minus the entropy of w on a fixed 6⁴ θ grid. It has its own λ.
- **Baselines:**
  - none (act on the prior);
  - random probes;
  - fixed (all four probes);
  - oracle (planner given the true θ's success row);
  - a two-step lookahead ablation.

**Reality-gap world** (`probing/gap/`), used only for testing; never seen by the beliefs, selectors or planner. At the reported 30% level:
- actuator backlash, damping and friction-loss changes;
- per-joint load scale (±5%) and bias;
- slightly higher sensing noise;
- a stiffer, differently damped contact model.

**Evaluation** (`scripts/run_ladder.py`, `scripts/matched_cost.py`):
- Every policy sees the same object, sensor-noise streams and execution seed (paired design).
- Probes and the chosen task action run in live simulation of the evaluation world.
- Each adaptive selector is swept over λ, giving success-versus-cost curves.
- **Headline statistic:** mean success over the cost range the two curves share, interpolated, with no probing anchoring cost 0. Its CI comes from a paired bootstrap over test objects.
- 1 seed × 1500 objects × 3 tasks × 20 policies per condition; 384k episodes in total for the final runs.

## 3. Results

![Success vs. probe cost](results/figures_final/success_vs_cost.png)

### RQ1: task-aware vs. information gain

**Baseline table** (success %, with mean probe cost in brackets for the adaptive selectors). Probing everything costs 3.5.

| Condition | Task | No probing | All probes | Task-aware λ = 0.08 | Oracle |
| --- | --- | --- | --- | --- | --- |
| PF, nominal | Lift | 48.8 | 83.5 | 84.1 (1.79) | 83.3 |
| | Push | 55.7 | 77.2 | 77.2 (1.36) | 76.3 |
| | Carry | 47.5 | 70.5 | 70.2 (2.03) | 81.3 |
| GRU, nominal | Lift | 48.8 | 84.9 | 83.7 (1.51) | 83.3 |
| | Push | 55.7 | 80.1 | 78.5 (1.46) | 76.3 |
| | Carry | 47.5 | 76.5 | 73.5 (1.78) | 81.3 |
| GRU, gap 30% | Lift | 48.3 | 81.6 | 78.8 (1.44) | 74.8 |
| | Push | 50.5 | 73.6 | 71.9 (1.54) | 46.0 |
| | Carry | 44.5 | 65.2 | 59.1 (1.83) | 73.7 |

**Matched-cost comparison with information gain** (full table in `RESULTS.md`, FINAL section):
- Task-aware ≥ information gain in **17 of 18** condition × task cells: **12 significantly better** and 5 ties within the CI.
- The typical margin is **+1 to +3 points** of curve-average success, largest and most consistent on lift and place (+1.7 to +3.2).
- The one significant loss is wide-box push (−6.1). There the grasp probes physically misbehave and the belief support does not cover the shape.

**Cost to reach near-full-probing success** (all-probes success − 2 points; interpolated from the λ sweep, point estimates):

| Condition | Lift: task-aware / info gain | Push | Carry |
| --- | --- | --- | --- |
| PF, nominal | 1.54 / 2.09 | 0.79 / 1.31 | 1.34 / 1.76 |
| GRU, nominal | 1.33 / 1.88 | 1.36 / 1.48 | 2.03 / 2.54 |
| PF, gap 30% | 2.02 / 2.67 | 0.52 / 1.45 | 1.02 / 1.76 |
| GRU, gap 30% | 2.13 / 3.47 | 1.45 / 2.49 | 2.92 / 3.47 |

**Answer to RQ1: yes, but the effect is modest.**
- Task-aware gets to the same success level with 8–64% less probing cost than information gain (median 29%).
- Both get there with roughly half the cost of probing everything.
- Success *at* a given cost differs by only 1–3 points, because the two curves converge once the budget allows the informative probes anyway.

### RQ2: the probes change with the task

![Probe choice per task](results/figures_final/probe_choice.png)

Same 1500 objects; task-aware at λ = 0.08 and information gain at λ = 0.8, which run at similar mean cost.
- **Information gain's probe mix is identical across tasks** to within about 2 points, as it must be.
- **Task-aware uses different probes per task,** in line with physical intuition. Pushing relies on the two pushes and rarely tilts (PF: tilt in 37% of push episodes against 97% for lift). Lift and carry rely on the mass and CoM probes.
- **On the same object, task-aware runs a different probe set under different tasks for 96–97% of objects.** Information gain does so for 60–74%, a rate that comes only from noisy readings.
- **Task-aware also stops earlier:** 1.4–2.2 probes against 2.1–2.8.
- **Which mass/CoM probe is preferred depends on the belief.** The PF prefers tilt; the GRU prefers small lift, whose raw load trace it can exploit. The explicit PF summarises the trace in three hand-picked features and loses that information.

### RQ3: stopping-rule calibration

Setup (`scripts/stopping_check.py`):
- PF belief, nominal world, task-aware selection.
- 900 test objects × 3 tasks.
- At *every* decision point the world is branched: act now, or run each available probe once in live simulation, update and then act.
- Each branch executes the task 8 times with shared seeds.
- The realized gain of a probe is the change in measured success. Its net value subtracts λ × cost.

![VOI calibration](results/figures_final/voi_calibration_0.08.png)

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

### RQ4: robustness

- **Sensor noise** (0.5–4× all noise standard deviations, beliefs re-estimated at each level):
  - Probing still adds 10–20 points over no probing at 4× noise.
  - Task-aware ≥ information gain at every level, by +3 to +7 points on lift.
  - Noise hurts the oracle as well, since pose error degrades execution. It also degrades the probes themselves: at 2× noise, tilt within-object noise rises 9–30×, because the grasp is placed less precisely.
- **Reality gap 30%:**
  - Every method loses 3–13 points.
  - The oracle that knows the true θ but uses nominal-physics success tables drops to 46% on push. Probing in the true world reaches 69–74%.
  - Part of the mismatch is absorbed because probe readings come from the true world: the belief moves to library objects that *behave like* the object in the gap world. This is useful, but it is not identification of θ.
  - Task-aware's advantage persists (+1.7 to +2.7 on lift and push).
  - Gap levels of 50% and above broke the scripted controller, so they are not reported.
- **Held-out shapes:**
  - Mild (medium box, short bottle): success is 33–65%, against an oracle of 68–80%.
  - Hard (wide box): the grasp probes misbehave, and probing can be worse than not probing (push).
  - The GRU transfers better to the mild shapes (medium box lift / push / carry 81 / 62 / 56 against the PF's 73 / 30 / 40).
  - Robust outlier rejection rescues the PF on the wide box (fixed-probe push 11% → 50%). It does not close the gap to the oracle.

### Explicit vs. learned belief

- **The GRU ensemble beats the particle filter with the same probes** (all four probes: lift / push / carry 84.9 / 80.1 / 76.5 against 83.5 / 77.2 / 70.5). The lead holds in the gap world (all probes, gap 30%: 81.6 / 73.6 / 65.2 against 76.5 / 68.2 / 57.4).
- **The task-aware advantage holds under both beliefs.** The GRU needed its own lookahead: driving the GRU with particle-filter lookahead inflated an earlier result (+9.6 points, later corrected to +2.7).

## 4. Relation to prior work

Liang et al. (RSS 2020) already show that task-oriented exploration beats task-agnostic exploration, so we do not claim that.

| | Liang et al. 2020 | This work |
| --- | --- | --- |
| Exploration | Learned continuous exploration policy per task | Online selection among discrete probes with different costs |
| Objective and stopping | Task regret, fixed horizon | Value of information per unit cost, with explicit stopping |
| Estimate | Point estimate | Posterior: explicit and learned beliefs compared |
| Tasks per object | One task per experiment | One object evaluated under three tasks |
| Sensing | Force sensing | Servo-level sensing only |
| Reality gap | — | Mismatched world |
| Statistics | Means and standard deviations | Matched-cost curves with paired bootstrap CIs |
| Hardware | Real robot | Simulation only (no real robot) |

ASID (2024) is the Fisher-information counterpart of our information-gain baseline. Details: `RELATED_WORK.md`.

## 5. Limitations

- **Simulation only.** The "reality gap" is a second simulator, not reality.
- **Limited seeds.** We repeated the runs with three episode seeds (PF) and three GRU training seeds; the sign held in 27 of 27 runs, with a spread of about ±1 point. The libraries were built only once.
- **Myopic, library-bound decisions.**
  - Values and posteriors live on a fixed support of 2048 objects per shape.
  - Success tables come from 2 runs per action, so they are noisy and carry a winner's-curse bias in the planner's expected success (see RQ3).
  - Two-step lookahead added nothing significant.
- **Fixed, hand-designed probes and open-loop task actions.**
- **Effect size.** The task-aware advantage at matched cost is small compared with the gain from probing at all, and from a better belief.
- **Unseen geometry breaks the probes.** No belief fixes a probe that physically misbehaves.

## 6. Reproducing

```bash
.venv/bin/python scripts/build_library.py ...          # libraries
.venv/bin/python scripts/gen_gru_data.py ... && scripts/train_gru.py ...
.venv/bin/python scripts/run_ladder.py --belief pf --robust --observe sim --execute sim \
    --truth-lib results/libraries/test.npz --world nominal --lambdas task_aware=... info_gain=... --output ...
.venv/bin/python scripts/matched_cost.py ...; scripts/make_figures.py ...; scripts/probe_choice.py ...
.venv/bin/python scripts/stopping_check.py --out ...; scripts/stopping_report.py ...
```

Exact arguments for each run are stored in its `run.json` in `$DATA_ROOT/results/final/`.
