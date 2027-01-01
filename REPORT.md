# Probe Only What the Task Needs: Task-Aware Physical Probing Under a Reality Gap

*Technical report draft (2026-11-28). Simulation only. Full results and the CPU replication are in [RESULTS.md](RESULTS.md).*

## Abstract

A robot handed an unfamiliar object must decide whether to probe it, which probe to use and when to stop, before doing a task whose success depends on hidden physics: mass, friction and centre of mass.

We study this with a simulated SO-101-class arm in MuJoCo that has only servo-level sensing: noisy joint encoders and coarse load readings, with no force/torque sensor.

**Setup:**
- A posterior over the hidden properties is kept on a fixed library of simulated objects. It is either an explicit particle filter or a learned GRU ensemble.
- Probes are chosen by their myopic value of information *for the current task*: the expected gain in task success minus λ × the probe's cost. Probing stops when no probe is worth its cost.
- We compare against task-agnostic information gain (the same loop, but the value is entropy reduction) and against no-probing, random, all-probes and oracle baselines.
- Testing uses 1500 held-out objects and three tasks on the same objects (lift-and-place, push-to-target, carry-with-tilt), with execution in live simulation.

**Findings**

- **Task-aware probing improves matched-cost success by a median of 1.9 percentage points.** Ten of twelve primary GPU comparisons have paired 95% intervals above zero. The CPU study found a similar effect, and the sign held in all 27 CPU repeat runs.
- **Probe choice depends on the task.** Across the three reported comparisons, task-aware selection used different probe sets across tasks on 94–97% of objects, versus 60–79% for information gain.
- **The stopping rule makes the right call on average.** At stop decisions, one more probe loses 4.8–9.9 points after accounting for its cost. Predicted gains still overstate realized gains.
- **In the perturbed world, the GRU with all probes reaches 74% on push**, compared with 57% for an oracle that knows the hidden properties and plans with nominal physics.
- **An independently simulated library for an unseen shape largely closes the push gap to the oracle.** Wide-box carry remains difficult, with 40% success against an 89% oracle.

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
- MuJoCo Warp 3.17 for the main GPU experiments and MuJoCo 3.17 for the CPU replication, both with the SO-101 MJCF from TheRobotStudio.
- The object is a thin shell plus a hidden point weight. Friction and CoM are set per object.
- Sensing mimics Feetech servos: 4096-tick encoders with noise, low-passed and quantised load with noise, and a noisy object pose estimate (4 mm, 2°).
- Probes start from a canonical pose relative to the *estimated* object pose, so pose noise propagates into the probe readings.

**Property library** (`probing/library/`). A fixed support of simulated objects; each row holds:
- θ and the shape;
- per-probe features: 3 summaries per probe, the mean over 6 noisy runs;
- the per-object feature variance;
- per-action success: the mean of eight noisy task runs in the main experiments and two in the CPU replication.

The study uses these object splits.

| Split | Objects |
| --- | --- |
| Train (belief support) | 2048 per shape |
| Validation (CPU study) | 300 per shape |
| Test | 500 per shape |
| Held-out shape evaluation | Medium box and short bottle, 300 each. Wide box, 500 |
| Held-out shape-specific support | 2,048 independently sampled objects per new shape |

**Beliefs.** The shape is visible, so beliefs use matching library objects when available. The held-out PF experiment compares pooling all three training shapes with simulating support for each new shape in advance.

- **Particle filter.** Weights on the library support, with a diagonal Gaussian likelihood on probe features. The noise is pooled per shape from the stored variances. A robust variant leaves the belief unchanged when a reading lies outside the predictive ellipsoid of every non-negligible particle.
- **GRU ensemble.**
  - Five GRUs read the *raw* 64 × 12 servo sequences of each probe and output a Gaussian over θ.
  - The GPU ensemble is trained on 60,000 simulated histories and mapped back onto library weights by wᵢ ∝ p(θᵢ).
  - On the GPU held-out history split at four probes, the RMSE is 22 g for mass, 0.06 for friction and 7 / 5 mm for CoM x / y. Empirical coverage of the nominal 90% intervals is 0.95–0.99.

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

**Evaluation** (`scripts/run_ladder_batched.py`, `scripts/matched_cost.py`):
- Every policy sees the same object, sensor-noise streams and execution seed (paired design).
- Probes and the chosen task action run in live simulation of the evaluation world.
- Each adaptive selector is swept over λ, giving success-versus-cost curves.
- **Headline statistic:** mean success over the cost range the two curves share, interpolated, with no probing anchoring cost 0. Its CI comes from a paired bootstrap over test objects.
- The four primary GPU conditions each use episode seed 0, 1,500 objects, three tasks and 16 policies (72,000 episodes per condition). The held-out ladders add 105,600 episodes.

## 3. Results

Success is the percentage of episodes that meet the task's tolerance; higher is better. Probe cost is the summed cost of the probes run, so lower is cheaper. Differences are in percentage points, and bracketed ranges are 95% bootstrap intervals.

![GPU success versus probe cost for the primary conditions and the wide-box fallback](results/figures_g5/success_vs_cost.png)

*Success (%) against mean probe cost per episode; columns are tasks and rows are belief and world. **Up and to the left is better.** Orange (task-aware) and blue (information gain) dots are λ settings. Baselines: no probing (grey ×), random (grey ▽), all probes (black ◆) and the oracle (green ★, no probes, cost 0). Bands and error bars are 95% bootstrap intervals over test objects. Y ranges differ by column. The bottom row is the wide box with pooled-shape fallback support.*

### RQ1 — Task-aware selection versus information gain

Success is measured in percent; higher is better. Probing everything costs 3.5. Parentheses show mean probe cost for task-aware at λ = 0.08. The oracle is a reference, not a competing method.

| Condition | Task | No probing | All probes | Task-aware λ = 0.08 | Oracle |
| --- | --- | --- | --- | --- | --- |
| PF, nominal | Lift | 49.0 | 83.7 | 83.7 (1.78) | 90.3 |
| | Push | 54.8 | 78.4 | 76.7 (1.21) | 84.0 |
| | Carry | 46.8 | 71.0 | 71.9 (2.03) | 89.9 |
| GRU, nominal | Lift | 49.1 | 86.8 | 83.9 (1.39) | 90.5 |
| | Push | 55.5 | 83.1 | 79.1 (1.37) | 84.3 |
| | Carry | 46.7 | 76.0 | 73.9 (1.77) | 89.9 |
| PF, gap 30% | Lift | 47.7 | 77.3 | 76.1 (1.92) | 83.3 |
| | Push | 51.7 | 71.3 | 71.7 (1.20) | 56.9 |
| | Carry | 44.1 | 58.8 | 57.1 (2.10) | 82.2 |
| GRU, gap 30% | Lift | 48.1 | 81.5 | 77.8 (1.39) | 82.8 |
| | Push | 50.8 | 73.9 | 72.3 (1.45) | 56.5 |
| | Carry | 44.1 | 59.3 | 57.3 (1.85) | 82.2 |

At matched cost, task-aware leads by **2.0–3.0 percentage points on lift** and **1.7–2.4 on push** across the four primary conditions. Carry ranges from −0.5 to +3.1 points. Ten of twelve paired 95% bootstrap intervals lie above zero, including the borderline GRU gap carry comparison. The nominal PF and gap PF carry intervals include zero. CPU runs show a similar advantage on lift and push. [Full matched-cost table and CPU comparison](RESULTS.md#rq1--success-at-matched-probe-cost)

The table below estimates the cost to reach within two points of all-probes success, using linear interpolation from the λ sweep and the no-probing anchor. Each cell gives task-aware / information gain; lower is better. A dash means both sweeps fell short.

| Condition | Lift | Push | Carry |
| --- | --- | --- | --- |
| PF, nominal | 1.59 / 2.02 | 1.10 / 2.02 | 1.36 / 1.57 |
| GRU, nominal | 1.70 / 1.94 | 2.09 / 1.85 | 1.79 / 2.44 |
| PF, gap 30% | 1.87 / 2.81 | 0.56 / 1.45 | 1.23 / 1.99 |
| GRU, gap 30% | — | 1.27 / 1.40 | 1.81 / 1.04 |

Task-aware needs less cost in nine cells, while information gain needs less cost for nominal GRU push and gap GRU carry. These are point estimates at a single success threshold. The matched-cost comparison averages over the whole shared range.

### RQ2 — The probes change with the task

![GPU probe choice per task](results/figures_g5/probe_choice.png)

*Percentage of episodes that ran each probe (colours), per task, for task-aware (left group) and information gain (right group) in each panel. Bars need not sum to 100% because an episode can run several probes.*

On the same 1,500 objects, we compare task-aware at λ = 0.08 with information gain at λ = 0.8. Information gain's per-probe frequencies vary by at most about two percentage points across tasks. Its probe sets can still vary for individual objects when observations or lookahead samples change. In the table, a higher share means probe choice depends more on the task; information gain's share is the floor that noisy readings alone produce.

| Condition | Objects with a different probe set across tasks, task-aware | Information gain |
| --- | --- | --- |
| PF, nominal | 97% | 60% |
| GRU, nominal | 94% | 78% |
| GRU, gap 30% | 95% | 79% |

For nominal PF, task-aware tilt is selected for 97% of lift episodes and 28% of push episodes. Nominal GRU often uses small lift for lift-and-place (81%). Task-aware averages 1.4–2.2 probes across the plotted settings, while information gain averages 2.2–2.7.

### RQ3 — Stopping-rule calibration

For the nominal PF, we branched each decision on 900 test objects across three tasks. One branch acts immediately, and each alternative branch runs one remaining probe and then acts. Branches share eight task-execution seeds. Net gain subtracts λ times probe cost from realized success gain. At stop decisions the table shows the probe with the highest predicted net value among those still available.

![GPU value-of-information calibration at lambda 0.08](results/figures_g5/voi_calibration_0.08.png)

*Predicted gain in task success from one more probe (x, points) against the gain measured by running it and then acting (y). Points are bins with edges at 0, 0.5, 2, 5, 10 and 20 predicted points and include every available probe at every decision, not only the chosen one. The dashed diagonal is perfect calibration; closer is better, and points below it mean the estimate is over-optimistic. Error bars are 95% bootstrap intervals resampled by object and task. Takeaway: realized gain rises with predicted gain but falls short of it.*

In the table, *Continue* rows score the probe the rule chose and *Stop* rows the best remaining probe it declined. Gains are in points. A good stopping rule has realized net above zero when it continues and below zero when it stops.

| λ | Decision | n | Predicted gain | Realized gain [95% CI] | Realized net [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.08 | Continue | 4,876 | 22.1 | +15.8 [14.8, 16.9] | **+8.6 [7.6, 9.6]** |
| 0.08 | Stop | 2,506 | 1.5 | −0.5 [−1.2, 0.1] | **−4.8 [−5.5, −4.1]** |
| 0.3 | Continue | 1,880 | 27.2 | +22.8 [20.8, 24.8] | **+5.0 [3.1, 7.1]** |
| 0.3 | Stop | 2,691 | 8.2 | +6.3 [5.1, 7.5] | **−9.9 [−11.1, −8.7]** |

The chosen probe pays for itself on average at both penalties. A further probe at stop decisions has negative mean net value for every task. Gain estimates still run high. At λ = 0.08, probes predicted to add 7.2 points on average add 3.6 points in simulation. For continued probes, the realized share of predicted gain rose from 66% to 72% at λ = 0.08 and from 79% to 84% at λ = 0.3. [Calibration at λ = 0.3](results/figures_g5/voi_calibration_0.3.png)

The CPU draft attributed most of the optimism to selecting actions from noisy two-trial success tables. The remaining gap with eight trials weakens that explanation. The backend and trial count changed together, so their individual contributions remain unresolved. Fixed support, 16-sample lookahead and possible PF overconfidence are candidates for further study. The experiment measures the net value of a single additional probe followed by acting.

### RQ4 — Robustness

**Sensor noise.** In the CPU sweep over 0.5–4× sensor noise, probing still adds 10–20 points at 4× noise. Task-aware matches or exceeds information gain at every tested level, with gains of 3–7 points on lift. Pose error also degrades the execution of the oracle's actions.

**Reality gap.** In the GPU rerun, all-probe success drops by about 4–17 points at gap level 30% across beliefs and tasks. On push, the nominal-physics oracle drops from about 84% to 57%, while the GRU with all probes reaches 74%. On lift, the GRU and oracle score 81.5% and 82.8%. Probe observations reflect the perturbed world, so the belief can favour nominal library objects that behave similarly under the probe. The scripted controller failed at gap levels of 50% and higher in the CPU sweep.

**Unseen shapes.** We compared pooling familiar shapes with precomputing a nominal library of 2,048 objects for each visible new shape. The evaluation set and nominal truth tables were shared. The two mild shapes are medium box and short bottle. The table gives success in percent with all four probes, plus the oracle for reference; higher is better.

| Shape group | Lift | Push | Carry |
| --- | --- | --- | --- |
| Mild, fallback | 64.7 | 37.8 | 40.5 |
| Mild, shape-specific | 79.5 | 76.0 | 58.3 |
| Mild, oracle | 90.5 | 80.2 | 88.3 |
| Wide box, fallback | 60.2 | 53.4 | 36.2 |
| Wide box, shape-specific | 79.0 | 94.4 | 40.0 |
| Wide box, oracle | 98.0 | 94.4 | 88.6 |

The PF rows use all four probes at the same cost. Shape-specific support brings push to within 4.2 points of the mild-shape oracle and matches the wide-box oracle. Wide-box lift gains 18.8 points, and wide-box carry gains only 3.8 points (95% paired CI −1.2 to 8.8). The no-probing wide-box push baseline also rises from 47.8% to 65.0%, showing that part of the benefit comes from planning with a shape-matched prior. With wide-box fallback, task-aware loses to information gain on push by 4.5 points at matched cost. With shape-specific support, their difference is −0.1 points and the CI spans zero. [Full held-out baselines and paired comparisons](RESULTS.md#rq4--simulating-a-library-for-each-unseen-shape)

**Explicit and learned beliefs.** With all probes, GRU gains 3.1, 4.7 and 5.0 points over nominal PF on lift, push and carry. In the gap, the gains are 4.2, 2.6 and 0.5 points. The GRU uses lookahead based on raw sequences from library objects. The CPU study found that substituting particle-filter lookahead for the GRU inflated its apparent task-aware advantage.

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

- **Simulation only.** The reality gap is a controlled perturbation of simulated physics and sensing. The work has yet to be validated on a physical arm.
- **Backend differences.** GPU and CPU per-action success tables correlate at 0.94–0.96 for most shape-task pairs and 0.72 for bottle push. The tables also differ in trial count. Both backends give a similar matched-cost advantage on the primary tasks.
- **Limited seeds.** The main GPU comparison uses one episode seed and one trained ensemble. The CPU seed repeats held the sign in 27 of 27 comparisons. The library was built once per split for each backend.
- **Myopic, library-bound decisions.** Each shape uses fixed support of 2,048 objects. The eight task trials per action still leave estimation noise, and one-step lookahead overstates gains. Two-step lookahead added no significant benefit in the CPU study.
- **Fixed probes and actions.** Hand-designed probes and open-loop actions can fail on new geometries. The shape-specific library improves several tasks, and a large carry gap persists on the wide box. The three new support tables took about 68 minutes to build on the shared GPU.
- **Modest effect size.** At matched cost, the gain from choosing probes for the task is smaller than the gain from probing at all.

## 6. Reproducing

Run from the repository root on the configured CUDA host. The [G5 scripts](scripts/g5/) keep large outputs under `$DATA_ROOT` (default `./data`). Set it to a disk with enough space and provision writable directories for the libraries, results, temporary files and Warp cache. This sequence builds the libraries, regenerates and trains the GRU, then evaluates the policies and the stopping rule.

```bash
DATA_ROOT=${DATA_ROOT:-$PWD/data}
G=$DATA_ROOT/g5
R=$DATA_ROOT/results/g5
export TMPDIR=$DATA_ROOT/tmp
export WARP_CACHE_PATH=$DATA_ROOT/warp_cache
export PROBING_GPU_MAX_WORLDS=16384
mkdir -p "$G/gru" "$R/rq3" "$TMPDIR" "$WARP_CACHE_PATH"
bash scripts/g5/build_libs.sh
bash scripts/g5/build_libs2.sh
.venv/bin/python scripts/gen_gru_data.py --library "$G/libs/train.npz" --n 60000 \
  --backend gpu --out "$G/gru/sim_train_gpu.npz"
.venv/bin/python scripts/train_gru.py --data "$G/gru/sim_train_gpu.npz" \
  --seed 42 --epochs 40 --batch-size 512 --device cuda --output "$G/gru/seed0"
bash scripts/g5/run_all.sh
bash scripts/g5/rq3.sh
```

Generate the matched-cost tables and figures from the saved episodes and decisions.

```bash
.venv/bin/python scripts/matched_cost.py --boot 300 "$R"/{pf_test_nominal,gru_test_nominal,pf_test_reality_gap_030,gru_test_reality_gap_030,pf_heldout_mild,pf_heldout_wide,pf_heldout_mild_otf,pf_heldout_wide_otf}
.venv/bin/python scripts/make_figures.py --results "$R" --out results/figures_g5
.venv/bin/python scripts/probe_choice.py --results "$R" --out results/figures_g5
for lambda in 0.08 0.3; do
  .venv/bin/python scripts/stopping_report.py "$R/rq3/decisions_lambda$lambda.jsonl" \
    --fig "results/figures_g5/voi_calibration_$lambda.png"
done
```

Exact ladder arguments are in each run's `run.json` under `$DATA_ROOT/results/g5/`. CPU outputs and repeat runs are documented in [RESULTS.md](RESULTS.md).
