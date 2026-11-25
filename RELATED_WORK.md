# Related work check

This is a first pass from a web search on 2026-11-25, not a full literature review. Read the papers before claiming anything.

## Closest prior work

**Liang et al., "Learning Active Task-Oriented Exploration Policies for Bridging the Sim-to-Real Gap", RSS 2020** ([arXiv 2006.01952](https://arxiv.org/abs/2006.01952)).

- Learns exploration actions that identify the *task-relevant* system parameters.
- Compares them directly against task-agnostic exploration, and finds task-oriented exploration improves task performance.
- **This is the closest prior work to our headline claim.** We cannot claim "task-aware beats task-agnostic probing" as new in itself.

**ASID: Active Exploration for System Identification in Robotic Manipulation** ([arXiv 2404.12308](https://arxiv.org/abs/2404.12308)).

- Chooses exploration by Fisher information to identify physics parameters, then uses them downstream.
- Its selection is task-agnostic, so it is a natural counterpart to our `info_gain` baseline.

## Other relevant work

- **Probing mass, CoM and friction by pushing, tipping or tactile contact:**
  - Push to know! ([2308.01001](https://arxiv.org/abs/2308.01001));
  - mass distribution via non-prehensile pushing ([1907.03964](https://arxiv.org/abs/1907.03964));
  - belief-space active tactile perception ([2312.00215](https://arxiv.org/abs/2312.00215));
  - sub-critical tipping for CoM estimation ([2609.12894](https://arxiv.org/abs/2609.12894)).
- **Property-aware grasping:** ViTacPhys ([2608.21355](https://arxiv.org/abs/2608.21355)).
- **Survey:** active visual and interactive perception ([2512.03687](https://arxiv.org/abs/2512.03687)).

## Liang et al. 2020: what they do and don't do (read 2026-11-26)

Sources: arXiv HTML v2. Sections I–IV were read verbatim. The real-robot sections were read only through a summary, so verify the pouring and dragging numbers before quoting them.

**What they do:**
- **Exploration** is a *continuous, learned exploration policy*, for example a linear feedback controller, trained by reinforcement learning. The objective is task regret, E_θ[J(π(θ̂), θ) − J(π(θ), θ)], plus a trajectory regulariser.
- **The task-agnostic baseline** is the same policy class trained to minimise parameter error E‖θ̂ − θ‖².
- **Estimation** gives a *point estimate* θ̂: closed-form least squares, or a REPS sim-to-real fit. There is no posterior and no learned belief.
- **The exploration horizon is fixed.** There are no per-action costs and no stopping rule.
- **Experiments:**
  - an LQR system in simulation;
  - real-robot pouring: two cup masses, Franka arm, force sensing;
  - real-robot box dragging: frictions and mass.
- **Each task gets its own exploration policy.** They never run the same object under several tasks.
- **Statistics** are means and standard deviations, with no significance tests.

## Narrowed contribution

We do **not** claim that task-oriented exploration beating task-agnostic exploration is new; Liang et al. 2020 show this.

Our differences, now checked against the Liang et al. 2020 text:

1. **The same hidden object is evaluated under three tasks, with an online decision of what to probe for each task.**
   - On the same 1500 test objects, task-aware selection picks a different probe set across tasks for 96–97% of objects. Information gain does so for 60–74%, a rate that comes only from noisy readings ("RQ2" in `RESULTS.md`).
   - Liang et al. train one exploration policy per task.
2. **A belief-space, decision-theoretic formulation.** Liang et al. use a point estimate with a fixed horizon and no action costs. We have:
   - a posterior over properties;
   - discrete probes with different costs;
   - a myopic value-of-information rule (expected gain in task success minus λ × cost), with an explicit stopping rule;
   - full success-versus-probe-cost curves, compared at matched cost with paired bootstrap CIs.
3. **Explicit and learned beliefs compared under the same selector** (particle filter against GRU ensemble). Liang et al. do not compare beliefs. The learned belief is better (+1 to +6 points) and changes *which* probes task-aware selection prefers.
4. **A reality-gap study with mismatched actuators, sensing and contact.** Probing in the true world beats the oracle that assumes nominal physics on push (74% against 46% at 30% gap). This differs from Liang et al.'s sim-to-real setting, which is a parameter fit under an assumed-correct model class.
5. **Servo-level sensing only** (SO-101 class): noisy joint positions and load, no force/torque sensor. Liang et al. use a Franka with force sensing.

**Weaknesses relative to Liang et al.:**
- We have no real-robot experiments; ours are simulation only.
- Our probes are a fixed hand-designed set, whereas their exploration *trajectories* are learned.
