# GPU backend: batched MuJoCo Warp simulation

The GPU backend runs probes, tasks, library builds and ladder evaluations with `mujoco_warp`, simulating many objects in parallel. The CPU simulator (`probing/sim/`) stays as the reference implementation.

## Feasibility (2026-11-26)

Environment: `mujoco-warp 3.17.0` and `warp-lang 1.19.0` (matching `mujoco 3.17.0`), on an RTX PRO 6000. Other jobs shared the GPU, leaving about 18 GB free.

**Throughput, idle box scene with CUDA graph capture** (simulation steps summed over all worlds per second; higher is faster):

| Setup | World-steps/s |
| --- | --- |
| GPU, 1024 worlds | 3.0 M |
| GPU, 8192 worlds | 15 M |
| GPU, 32768 worlds | 12 M |
| CPU, one core | 86 k |

**Settings and capabilities:**
- `put_data(m, d, nworld=n, nconmax=24, nccdmax=8, njmax=96)` works. These limits are **per world**, not totals.
- Per-world model fields are supported via the leading `*` dimension: `body_mass`, `body_ipos`, `body_inertia`, `body_iquat`, `geom_friction`, `geom_size`, `dof_damping`, `dof_frictionloss`, `actuator_gainprm`, `actuator_biasprm` and `actuator_forcerange`.
- Batched point Jacobians are available as `mujoco_warp._src.support.jac`. Kinematics and com_pos are available for IK.

**Development notes:**
- Warp's CPU device (`wp.set_device("cpu")`, small `nworld`) runs the same code without CUDA, slowly. The test suite uses it, so the GPU code paths are tested on machines without a GPU.
- `WARP_CACHE_PATH` should point to a writable directory with enough space for compiled kernels.

## Design

**Backend split.** The physics differ slightly from the CPU backend: the contact solver, cone handling and float32. So the GPU backend is a **new simulator backend**, not a bit-exact copy. All libraries and results are regenerated on it, and parity with the CPU backend is checked statistically (`scripts/gpu_parity.py`).

**Batched interface** (`probing/gpu/__init__.py` re-exports):

```python
run_probes(probe: str, shape: str, thetas: np.ndarray,        # (n, 4) THETA_NAMES order
           seeds: np.ndarray, cfg: dict, noise: bool = True,   # (n,) uint64, one RNG per object
           backend: str = "gpu") -> list[ProbeResult]
run_tasks(task: str, shape: str, thetas: np.ndarray, action_indices: np.ndarray,
          seeds: np.ndarray, cfg: dict, backend: str = "gpu") -> list[TaskResult]
```

- **Backends:**
  - `"gpu"` is mujoco_warp on CUDA.
  - `"warp_cpu"` is the same code on Warp's CPU device, used by the tests.
  - `"reference"` loops the CPU functions `probing.sim.probes.run_probe` and `probing.sim.tasks.run_task` with `np.random.default_rng(seed)`. It is the oracle for semantics and lets integration code be tested without Warp.
- **Results** have the same `ProbeResult` and `TaskResult` types and meaning as the CPU simulator: same features, same `SEQ_LEN × SEQ_CHANNELS` sequence and same margin definition.
- **Randomness.** Per-object randomness (reset noise, pose estimate, sensor noise) comes from `np.random.default_rng(seed)` on the host. Draw order need not match the CPU code.
- **Heterogeneous batches.** One batch is one shape and one world config. Actions whose timelines differ (e.g. push durations) are split internally into sub-batches with identical tick schedules.

**Inside the GPU backend** (`probing/gpu/`):
- **`batch_env.py`.** Builds the MjModel from `probing.sim.scene.scene_xml` and calls `put_model`, overriding per-world fields from θ (reusing `scene.inertial`).
  - Holds Data for `nworld`, plus a separate kinematics Data for IK and readout.
  - Reset applies per-world qpos noise.
  - Applies the gap-world actuator damping and frictionloss scales.
- **`controller.py`.** A batched port of `probing/sim/controller.py`:
  - control tick = `substeps` × `mjw.step`, captured once in a CUDA graph per batch shape;
  - minimum-jerk `move`;
  - per-world position-servo vs. torque mode, by swapping `actuator_gainprm` and `actuator_biasprm` rows per world;
  - per-world effort through `actuator_forcerange`;
  - backlash and delay (gap world);
  - batched damped least-squares IK on the kinematics Data;
  - batched site Jacobian and `qfrc_bias` for the impedance loops;
  - control-law arithmetic in torch on the GPU (`wp.to_torch`, zero copy).
- **`sensors.py`.** Per-tick recording of qpos[:6], actuator_force, object xpos and yaw into preallocated GPU buffers. Post-processing (quantisation, load scale/bias, low-pass `lfilter`, noise, `resample`) is vectorised over worlds.
- **`probes.py` and `tasks.py`.** Batched ports of `probing/sim/probes.py` and `tasks.py` with the same constants, timings and feature definitions.
- **`probing/batched_episode.py`.** Lock-step episode driver: all episodes advance together and probe requests are grouped by (probe, shape) into one batched call. It produces the same records as `scripts/run_ladder.py`; on the `reference` backend with library observations the results are identical.

## Parity with the CPU backend

`scripts/gpu_parity.py` compares, per shape, GPU and CPU probe-feature means (target: within about one pooled σ) and per-action task-success tables (target: correlation ≥ 0.8), and checks for the same qualitative failure modes. The GPU/CPU per-action success correlation clears the target for eight of nine shape-task pairs; bottle push remains below it at 0.72.

The three shape-specific libraries for unseen shapes took 68 minutes to build on the shared GPU. Results from the GPU evaluation are in [REPORT.md](REPORT.md) and [RESULTS.md](RESULTS.md).
