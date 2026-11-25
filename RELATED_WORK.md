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

## Narrowed contribution

We do **not** claim novelty for "task-oriented beats task-agnostic exploration" in general, since Liang et al. 2020 already show it.

Candidate differences to verify against Liang et al. 2020 and ASID:
1. **The same hidden object is evaluated under several tasks** (lift, push, carry/tilt), each needing different properties. We show the chosen probe sequence changes with the task (RQ2).
2. **An explicit decision-theoretic formulation:**
   - a discrete probe set with heterogeneous costs;
   - selection by expected task-success gain per unit cost, with a stopping rule;
   - full success-versus-probe-cost curves.
3. **A head-to-head comparison of explicit and learned beliefs** (particle filter against GRU ensemble) under the same selector. In our runs, the learned belief is better and widens the task-aware advantage.
4. **A reality-gap study,** with mismatched actuators, sensing and contact. Probing in the true world partly absorbs model mismatch (push: 69% against 46% for the nominal-physics oracle at 30% gap).
5. **Servo-level sensing only** (SO-101-class): noisy joint positions and load, no force/torque sensor.

**Action:** read Liang et al. 2020 in full and adjust these claims before writing the report.
