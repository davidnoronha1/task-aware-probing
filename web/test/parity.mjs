// Check the JS port against the Python simulator: bun web/test/parity.mjs
// 1. Noise-free, with Python's exact inertial frame: lift and tilt probes must match
//    bit-for-bit (IK, servo trajectories, sensing, features).
// 2. Contact-rich pushes and tasks are chaotic at rounding level, so compare noisy
//    ensembles against scripts/web/reference_stats.py instead.
import { readFileSync } from "fs";
import load from "@mujoco/mujoco";
import { Env, PROBES, TASKS, finish, inertial, runProbe, runTask } from "../js/sim.js";
import { Rng } from "../js/rng.js";

const here = new URL("..", import.meta.url).pathname;
const mj = await load();
const cfg = JSON.parse(readFileSync(here + "assets/config.json"));
const ref = JSON.parse(readFileSync(here + "test/reference_check.json"));
const vfs = new mj.MjVFS();
vfs.addBuffer("scene.mjb", new Uint8Array(readFileSync(here + "assets/bottle_scene.mjb")));
const env = new Env(mj, mj.MjModel.from_binary_path("scene.mjb", vfs), cfg.shapes.bottle, cfg.sim);
const zero = { normal: (mu) => mu, random: () => 0 };
let worst = 0, failures = 0;
const check = (label, a, b) => {
  const err = Math.abs(a - b) / Math.max(1e-6, Math.abs(b));
  worst = Math.max(worst, err);
  if (err > 1e-4) { failures++; console.log("MISMATCH", label, a, b); }
};
for (const row of ref) {
  const [mass, friction, com_x, com_y] = row.theta;
  const theta = { mass, friction, com_x, com_y };
  // Physics is chaotic in contact (1e-12 m CoM shifts change push features by tens of
  // percent), so use Python's exact inertial frame for a bit-level comparison, and
  // separately check that the JS inertial() agrees to rounding.
  const [ipos, inertia, iquat] = inertial(mj, cfg.shapes.bottle, theta);
  const [pyPos, pyInertia, pyQuat] = row.inertial;
  ipos.forEach((v, i) => check("ipos", v + 1, pyPos[i] + 1));
  inertia.forEach((v, i) => check("inertia", v, pyInertia[i]));
  // Compare the full tensors R diag(I) R^T: principal frames are only unique up to symmetry.
  const tensor = (q, d) => {
    const [w, x, y, z] = q;
    const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
    return R.flatMap((ri) => R.map((rj) => ri.reduce((s, v, k) => s + v * d[k] * rj[k], 0)));
  };
  const a = tensor(iquat, inertia), b = tensor(pyQuat, pyInertia), scale = Math.max(...pyInertia);
  a.forEach((v, k) => check("inertia tensor", v / scale + 1, b[k] / scale + 1));
  env.setTheta = (t) => {
    const m = env.model, i = env.obj;
    m.body_ipos.set(pyPos, 3 * i); m.body_inertia.set(pyInertia, 3 * i); m.body_iquat.set(pyQuat, 4 * i);
    m.body_mass[i] = t.mass; m.geom_friction[3 * env.shell] = t.friction;
    mj.mj_setConst(m, env.kin);
  };
  for (const p of ["small_lift", "tilt"]) {
    const r = finish(runProbe(env, cfg, p, theta, zero, false));
    r.features.forEach((v, i) => check(`${row.theta} ${p}[${i}]`, v, row.features[p][i]));
  }
}
console.log(`exact: worst relative error ${worst.toExponential(2)}, ${failures} mismatches`);

const stats = JSON.parse(readFileSync(here + "test/reference_stats.json"));
const original = Env.prototype.setTheta;
env.setTheta = original;
const rng = new Rng(7), n = stats.runs;
for (const row of stats.objects) {
  const [mass, friction, com_x, com_y] = row.theta;
  const theta = { mass, friction, com_x, com_y };
  for (const p of PROBES) {
    const f = Array.from({ length: n }, () => finish(runProbe(env, cfg, p, theta, rng)).features);
    f[0].forEach((_, k) => {
      const xs = f.map((r) => r[k]), m = xs.reduce((a, b) => a + b) / n;
      const sd = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
      const ref = row.probes[p];
      const z = (m - ref.mean[k]) / Math.sqrt((sd ** 2 + ref.std[k] ** 2) / n + 1e-18);
      const flag = Math.abs(z) > 4 ? "  <-- check" : "";
      if (flag) failures++;
      console.log(`${row.theta} ${p}[${k}] js ${m.toFixed(4)}±${sd.toFixed(4)}  py ${ref.mean[k].toFixed(4)}±${ref.std[k].toFixed(4)}  z=${z.toFixed(1)}${flag}`);
    });
  }
  for (const t of TASKS) {
    for (const ref of row.tasks[t]) {
      const wins = Array.from({ length: n }, () => finish(runTask(env, cfg, t, ref.action, theta, rng)).success).filter(Boolean).length;
      const pj = wins / n, pool = (pj + ref.success) / 2;
      const z = (pj - ref.success) / Math.sqrt(Math.max(pool * (1 - pool), 1 / n) * 2 / n);
      const flag = Math.abs(z) > 4 ? "  <-- check" : "";
      if (flag) failures++;
      console.log(`${row.theta} ${t} [${ref.action}] success js ${pj.toFixed(2)} py ${ref.success.toFixed(2)}${flag}`);
    }
  }
}
console.log(`${failures} failures`);
process.exit(failures ? 1 : 0);
