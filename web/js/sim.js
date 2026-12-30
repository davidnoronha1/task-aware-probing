// Line-by-line port of probing/sim/{scene,sensors,controller,probes,tasks}.py onto the
// MuJoCo WebAssembly bindings. Probes and tasks are generators that yield once per
// 50 Hz control tick, so the page can draw the live simulation while it runs.
// Python's round() rounds half to even; pyRound keeps the same tick counts.

export const PROBES = ["small_lift", "centre_push", "offcentre_push", "tilt"];
export const TASKS = ["lift_place", "push_to_target", "carry_tilt"];

export function pyRound(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const norm = (a) => Math.hypot(...a);
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const mean = (rows) => rows[0].map((_, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length);
const mean1 = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length;
const vec3 = (view, i) => [view[3 * i], view[3 * i + 1], view[3 * i + 2]];
const mat3 = (view, i) => Array.from(view.subarray(9 * i, 9 * i + 9));
// R^T v for a row-major 3x3 matrix.
const mulT = (R, v) => [0, 1, 2].map((j) => R[j] * v[0] + R[3 + j] * v[1] + R[6 + j] * v[2]);

export function dimensions(spec) {
  return spec.type === "cylinder" ? [spec.radius, spec.radius, spec.half_height] : spec.half_size.slice();
}

// Symmetric 3x3 eigendecomposition (cyclic Jacobi), eigenvalues ascending like numpy.eigh.
function eigh3(A) {
  const a = A.map((r) => r.slice());
  const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 50; sweep++) {
    const off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2;
    if (off < 1e-30) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-300) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  const order = [0, 1, 2].sort((i, j) => a[i][i] - a[j][j]);
  return [order.map((i) => a[i][i]), V.map((row) => order.map((i) => row[i]))];
}

export function inertial(mj, spec, theta) {
  const shell = spec.shell_mass;
  if (theta.mass < shell || theta.friction <= 0) throw new Error("Invalid object properties");
  const [x, y, z] = dimensions(spec);
  let offset = [theta.com_x, theta.com_y, 0];
  let diag;
  if (spec.type === "cylinder") {
    const scale = Math.max(1, norm(offset) / x);
    offset = offset.map((v) => v / scale);
    diag = [shell * (x * x / 4 + z * z / 3), shell * (x * x / 4 + z * z / 3), shell * (x * x / 2)];
  } else {
    offset = offset.map((v, i) => clip(v, -[x, y, z][i], [x, y, z][i]));
    diag = [y * y + z * z, x * x + z * z, x * x + y * y].map((v) => shell / 3 * v);
  }
  const fraction = 1 - shell / theta.mass;
  const oo = offset[0] ** 2 + offset[1] ** 2 + offset[2] ** 2;
  const I = [0, 1, 2].map((i) => [0, 1, 2].map((j) =>
    (i === j ? diag[i] : 0) + shell * fraction * ((i === j ? oo : 0) - offset[i] * offset[j])));
  const [moments, axes] = eigh3(I);
  const det = axes[0][0] * (axes[1][1] * axes[2][2] - axes[1][2] * axes[2][1])
    - axes[0][1] * (axes[1][0] * axes[2][2] - axes[1][2] * axes[2][0])
    + axes[0][2] * (axes[1][0] * axes[2][1] - axes[1][1] * axes[2][0]);
  for (let k = 0; k < 3; k++) axes[k][2] *= det;
  const quat = new mj.DoubleBuffer(4);
  mj.mju_mat2Quat(quat, axes.flat());
  const q = Array.from(quat.GetView());
  quat.delete();
  return [offset.map((v) => fraction * v), moments, q];
}

export class Env {
  constructor(mj, model, spec, sim) {
    this.mj = mj; this.model = model; this.spec = spec; this.sim = sim;
    this.nominal_damping = Array.from(model.dof_damping.subarray(0, 4));
    this.nominal_frictionloss = Array.from(model.dof_frictionloss.subarray(0, 4));
    this.data = new mj.MjData(model);
    this.kin = new mj.MjData(model);
    this.obj = model.body("object").id;
    this.hand = model.body("gripper").id;
    this.site = model.site("gripperframe").id;
    this.shell = model.geom("shell").id;
    this.pads = ["fixed_pad", "moving_pad"].map((n) => model.geom(n).id);
    this.size = dimensions(spec);
    this.jac = new mj.DoubleBuffer(3 * model.nv);
  }

  setTheta(theta) {
    const m = this.model, i = this.obj;
    const [pos, inertia, quat] = inertial(this.mj, this.spec, theta);
    m.body_ipos.set(pos, 3 * i);
    m.body_inertia.set(inertia, 3 * i);
    m.body_iquat.set(quat, 4 * i);
    m.body_mass[i] = theta.mass;
    m.geom_friction[3 * this.shell] = theta.friction;
    this.mj.mj_setConst(m, this.kin);
  }

  reset(rng, noise = true) {
    this.mj.mj_resetData(this.model, this.data);
    if (noise) {
      this.data.qpos[6] += rng.normal(0, .0006);
      this.data.qpos[7] += rng.normal(0, .0006);
    }
    this.model.actuator_forcerange[10] = -3.35;
    this.model.actuator_forcerange[11] = 3.35;
    this.mj.mj_forward(this.model, this.data);
  }

  // Jacobian rows restricted to the four arm joints, as a 3x4 nested array.
  jacSite(data) {
    this.mj.mj_jacSite(this.model, data, this.jac, null, this.site);
    const j = this.jac.GetView(), nv = this.model.nv;
    return [0, 1, 2].map((r) => [0, 1, 2, 3].map((c) => j[r * nv + c]));
  }
}

export class Sensors {
  constructor(env, cfg, rng, noise) {
    this.env = env; this.cfg = cfg.sensors; this.rng = rng; this.noise = noise;
    this.frames = [];
  }

  estimate() {
    const p = vec3(this.env.data.xpos, this.env.obj);
    if (this.noise) for (let k = 0; k < 3; k++) p[k] += this.rng.normal(0, this.cfg.obj_pos_noise_std / 5);
    return p;
  }

  sample() {
    const d = this.env.data, i = this.env.obj;
    this.frames.push([Array.from(d.qpos.subarray(0, 6)), Array.from(d.actuator_force),
      vec3(d.xpos, i), Math.atan2(d.xmat[9 * i + 3], d.xmat[9 * i])]);
  }

  readings() {
    const c = this.cfg, ticks = 2 * Math.PI / c.joint_pos_ticks_per_rev, alpha = c.load_lowpass_alpha;
    const q = this.frames.map((f) => f[0].map((v) => pyRound(v / ticks) * ticks));
    const raw = this.frames.map((f) => f[1].map((v) => c.load_scale * v + c.load_bias));
    const load = [];
    let state = raw[0].slice();
    for (const row of raw) {
      state = state.map((s, k) => alpha * row[k] + (1 - alpha) * s);
      load.push(state.map((v) => pyRound(v / c.load_quant) * c.load_quant));
    }
    const pos = this.frames.map((f) => f[2].slice());
    const yaw = this.frames.map((f) => f[3]);
    if (this.noise) {
      const r = this.rng;
      for (const row of q) for (let k = 0; k < 6; k++) row[k] += r.normal(0, c.joint_pos_noise_std);
      for (const row of load) for (let k = 0; k < 6; k++) row[k] += r.normal(0, c.load_noise_std);
      for (const row of pos) for (let k = 0; k < 3; k++) row[k] += r.normal(0, c.obj_pos_noise_std);
      for (let t = 0; t < yaw.length; t++) yaw[t] += r.normal(0, c.obj_yaw_noise_std);
    }
    return [q.map((row, t) => row.concat(load[t])), pos, yaw];
  }

  relative(q, pos) {
    const k = this.env.kin;
    k.qpos.set(q, 0);
    this.env.mj.mj_kinematics(this.env.model, k);
    return sub(pos, vec3(k.site_xpos, this.env.site));
  }
}

// Gaussian elimination with partial pivoting for the small IK system.
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

export class Controller {
  constructor(env, observe = null) {
    this.env = env; this.mj = env.mj; this.m = env.model; this.d = env.data;
    this.observe = observe;
    this.roll_bias = 0;
    this.substeps = Math.max(1, pyRound(1 / (env.sim.control_hz * this.m.opt.timestep)));
    this.dt = this.substeps * this.m.opt.timestep;
    this.command = Array.from(this.d.qpos.subarray(0, 6));
  }

  step() {
    for (let k = 0; k < this.substeps; k++) this.mj.mj_step(this.m, this.d);
  }

  ik(xyz, pitch = 0, roll = 0) {
    const k = this.env.kin, m = this.m, site = this.env.site;
    let q = [0, -.35, .85, 1.07, 1.52];
    let best = q.slice(), bestError = Infinity;
    for (let it = 0; it < 32; it++) {
      k.qpos.set(q, 0);
      this.mj.mj_kinematics(m, k);
      this.mj.mj_comPos(m, k);
      const jac = this.env.jacSite(k);
      const j5 = this.env.jac.GetView(), nv = m.nv;
      const residual = [...sub(xyz, vec3(k.site_xpos, site)),
        .1 * (Math.PI / 2 + pitch - (q[1] + q[2] + q[3])), .1 * (1.5221 + this.roll_bias + roll - q[4])];
      const error = norm(residual);
      if (error < bestError) { best = q.slice(); bestError = error; }
      if (error < 2e-6) break;
      const J = [0, 1, 2].map((r) => [0, 1, 2, 3, 4].map((c) => j5[r * nv + c]));
      J.push([0, .1, .1, .1, 0], [0, 0, 0, 0, .1]);
      const JJt = J.map((a, r) => J.map((b, c) => a.reduce((s, v, i) => s + v * b[i], 0) + (r === c ? 1e-6 : 0)));
      const y = solve(JJt, residual);
      const delta = [0, 1, 2, 3, 4].map((c) => J.reduce((s, row, r) => s + row[c] * y[r], 0));
      q = q.map((v, i) => clip(v + clip(delta[i], -.3, .3), m.jnt_range[2 * i], m.jnt_range[2 * i + 1]));
      void jac;
    }
    return best;
  }

  start(xyz, opening) {
    this.command = [...this.ik(xyz), opening];
    this.d.qpos.set(this.command, 0);
    this.d.ctrl.set(this.command, 0);
    this.mj.mj_forward(this.m, this.d);
  }

  effort(torque) {
    this.m.actuator_forcerange[10] = -torque;
    this.m.actuator_forcerange[11] = torque;
  }

  // Returns a restore function; the caller writes joint torques into biasprm[i*10].
  enterTorqueMode(damping) {
    const g = this.m.actuator_gainprm, b = this.m.actuator_biasprm;
    const gain = [0, 1, 2, 3].map((i) => g[10 * i]);
    const bias = [0, 1, 2, 3].map((i) => [b[10 * i], b[10 * i + 1], b[10 * i + 2]]);
    for (let i = 0; i < 4; i++) { g[10 * i] = 0; b[10 * i + 1] = 0; b[10 * i + 2] = -damping; }
    return {
      set: (torque) => { for (let i = 0; i < 4; i++) b[10 * i] = torque[i]; },
      restore: () => {
        for (let i = 0; i < 4; i++) {
          g[10 * i] = gain[i];
          b[10 * i] = bias[i][0]; b[10 * i + 1] = bias[i][1]; b[10 * i + 2] = bias[i][2];
        }
      },
    };
  }

  *move(seconds, xyz = null, opening = null, pitch = 0) {
    const start = this.command.slice(), end = start.slice();
    if (xyz !== null) end.splice(0, 5, ...this.ik(xyz, pitch));
    if (opening !== null) end[5] = opening;
    const n = Math.max(1, pyRound(seconds / this.dt));
    for (let i = 1; i <= n; i++) {
      const u = i / n, s = u ** 3 * (10 + u * (-15 + 6 * u));
      this.d.ctrl.set(start.map((v, k) => v + s * (end[k] - v)), 0);
      this.step();
      if (this.observe) this.observe();
      yield;
    }
    this.command = end;
  }
}

export const graspSite = (env, p) => add(p, [0, -(env.size[1] - .0031), .001]);

function* prepareGrasp(c, site, effort, baseline = 0) {
  c.start(add(site, [0, 0, .03]), 1.45);
  if (baseline) yield* c.move(baseline);
  yield* c.move(.28, site);
  c.effort(effort);
  yield* c.move(.28, null, -.13);
  yield* c.move(.12);
}

function* push(c, position, offset, distance, duration, velocityDrive = false) {
  const env = c.env, model = env.model;
  if (velocityDrive && (env.spec.type === "cylinder" || env.size[2] > .065)) {
    const priority = env.pads.map((p) => model.geom_priority[p]);
    const friction = env.pads.map((p) => model.geom_friction[3 * p]);
    try {
      for (const p of env.pads) {
        model.geom_priority[p] = 2;
        model.geom_friction[3 * p] = env.spec.type === "cylinder" ? .24 : .16;
      }
      return yield* stroke(c, position, offset, distance, duration, velocityDrive);
    } finally {
      env.pads.forEach((p, k) => { model.geom_priority[p] = priority[k]; model.geom_friction[3 * p] = friction[k]; });
    }
  }
  return yield* stroke(c, position, offset, distance, duration, velocityDrive);
}

function* stroke(c, position, offset, distance, duration, velocityDrive) {
  const env = c.env, d = c.d;
  const start = add(position, [-env.size[0] - .023, offset, .019 - env.size[2]]);
  if (env.size[2] > .065) start[2] -= .017;
  let opening = -.13;
  const isRound = env.spec.type === "cylinder";
  const tallSweep = velocityDrive && !isRound && env.size[2] > .065;
  if (tallSweep) { opening = .19; start[1] -= .006; }
  if (isRound) {
    opening = velocityDrive ? .66 : .47;
    const centering = velocityDrive ? .020 : .012;
    start[1] += -centering - offset;
    start[2] += -.013;
  }
  c.start(start, opening);
  yield* c.move(.14);
  const first = pyRound(d.time / c.dt);
  const ticks = Math.max(1, pyRound(duration / c.dt));
  const hold = velocityDrive ? 0 : Math.max(1, pyRound(.48 / c.dt));
  const speed = distance / duration * (isRound ? 2.2 : 1);
  const velocityGain = tallSweep ? 9 : 8;
  const torqueMode = c.enterTorqueMode(.22);
  try {
    for (let i = 0; i < ticks + hold; i++) {
      const u = Math.min((i + 1) / ticks, 1);
      const goal = add(start, [(distance + .012) * u, 0, 0]);
      if (isRound) {
        const angle = offset / .017 * (velocityDrive ? .38 : .95) * u;
        d.ctrl[4] = c.command[4] + angle;
        const dx = .027, dy = .012;
        goal[0] += dx * (1 - Math.cos(angle)) - dy * Math.sin(angle);
        goal[1] += dy * (1 - Math.cos(angle)) + dx * Math.sin(angle);
      }
      if (tallSweep) goal[2] += .004 * u;
      const jac = env.jacSite(d);
      const qv = Array.from(d.qvel.subarray(0, 4));
      const velocity = jac.map((row) => row.reduce((s, v, k) => s + v * qv[k], 0));
      const kx = env.size[0] > .04 ? 60 : 90;
      const sitePos = vec3(d.site_xpos, env.site);
      const force = [kx, 650, 1400].map((g, k) => (goal[k] - sitePos[k]) * g - velocity[k] * [13, 36, 48][k]);
      if (velocityDrive) {
        const ramp = Math.min((i + 1) * c.dt / .45, 1);
        force[0] = velocityGain * (ramp * speed - velocity[0]);
      }
      const torque = [0, 1, 2, 3].map((k) => jac.reduce((s, row, r) => s + row[k] * force[r], 0) + d.qfrc_bias[k]);
      if (velocityDrive) {
        for (let k = 0; k < 4; k++) {
          torque[k] += env.nominal_damping[k] * qv[k] + env.nominal_frictionloss[k] * Math.tanh(qv[k] / .04);
        }
      }
      const posture = 5 * (Math.PI / 2 - (d.qpos[1] + d.qpos[2] + d.qpos[3])) - .55 * (d.qvel[1] + d.qvel[2] + d.qvel[3]);
      for (let k = 1; k < 4; k++) torque[k] += posture;
      torqueMode.set(torque);
      c.step();
      if (c.observe) c.observe();
      yield;
    }
  } finally {
    torqueMode.restore();
  }
  const last = pyRound(d.time / c.dt);
  c.command = Array.from(d.qpos.subarray(0, 6));
  yield* c.move(.36, start);
  yield* c.move(.24);
  return [first, last];
}

function unwrap(xs) {
  const out = [xs[0]];
  let shift = 0;
  for (let i = 1; i < xs.length; i++) {
    const dd = xs[i] - xs[i - 1];
    let dm = ((dd + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    if (dm === -Math.PI && dd > 0) dm = Math.PI;
    if (Math.abs(dd) >= Math.PI) shift += dm - dd;
    out.push(xs[i] + shift);
  }
  return out;
}

export function* runProbe(env, cfg, probe, theta, rng, noise = true) {
  env.setTheta(theta);
  env.reset(rng, noise);
  const sensors = new Sensors(env, cfg, rng, noise);
  const c = new Controller(env, () => sensors.sample());
  const pos = sensors.estimate();
  let features;
  if (probe.endsWith("push")) {
    const offset = probe === "offcentre_push" ? .8 * env.size[1] : 0;
    const [first, last] = yield* push(c, pos, offset, .16, .80);
    const [seq, positions, yaw] = sensors.readings();
    const delta = sub(mean(positions.slice(-6)), mean(positions.slice(0, first)));
    features = [delta[0], mean1(seq.slice(first, last).map((r) => r[7]))];
    if (probe === "centre_push") {
      const n = Math.max(1, pyRound(.18 / c.dt));
      const stopped = mean(seq.slice(last - n, last).map((r) => r.slice(0, 6)));
      features.push(sensors.relative(stopped, pos)[0]);
    } else {
      const angle = unwrap(yaw);
      features.unshift(mean1(angle.slice(-6)) - mean1(angle.slice(0, first)));
    }
  } else {
    let site = graspSite(env, pos);
    if (probe === "tilt" && env.size[2] >= 2 * env.size[1]) site = add(site, [-.005, -.005, -.005]);
    yield* prepareGrasp(c, site, 2.5, .42);
    yield* c.move(.24);
    const base = sensors.frames.length;
    const up = add(site, [0, 0, .03]);
    yield* c.move(.40, up);
    yield* c.move(.50);
    const hold = sensors.frames.length;
    let plus, minus;
    if (probe === "tilt") {
      const middle = -.32;
      yield* c.move(.34, up, null, middle + Math.PI / 12);
      yield* c.move(.50);
      plus = sensors.frames.length;
      yield* c.move(.54, up, null, middle - Math.PI / 12);
      yield* c.move(.50);
      minus = sensors.frames.length;
    }
    yield* c.move(.46, site);
    c.effort(3.35);
    yield* c.move(.25, null, 1.45);
    const [seq, positions] = sensors.readings();
    if (probe === "small_lift") {
      const n = Math.max(1, pyRound(.20 / c.dt));
      const relative = (end) => sensors.relative(mean(seq.slice(end - n, end).map((r) => r.slice(0, 6))),
        mean(positions.slice(end - n, end)));
      const empty = Math.max(1, pyRound(.42 / c.dt));
      const baseline = mean(seq.slice(Math.max(0, empty - n), empty).map((r) => r.slice(7, 9)));
      const loads = sub(mean(seq.slice(hold - n, hold).map((r) => r.slice(7, 9))), baseline);
      features = [...loads, relative(hold)[2] - relative(base)[2]];
    } else {
      const n = Math.max(1, pyRound(.38 / c.dt));
      const high = mean1(seq.slice(plus - n, plus).map((r) => r[9]));
      const low = mean1(seq.slice(minus - n, minus).map((r) => r[9]));
      features = [high - low, .5 * (high + low), mean1(seq.slice(minus - n, minus).map((r) => r[8]))];
    }
  }
  return { probe, features, cost: cfg.probes[probe].cost };
}

export function* runTask(env, cfg, task, action, theta, rng) {
  const rules = cfg.tasks[task];
  env.setTheta(theta);
  env.reset(rng);
  const initial = vec3(env.data.xpos, env.obj);
  const camera = new Sensors(env, cfg, rng, true);
  const estimate = camera.estimate();
  const c = new Controller(env);
  let result;
  if (task === "lift_place") result = yield* liftPlace(c, initial, estimate, action, rules, camera);
  else if (task === "push_to_target") result = yield* pushToTarget(c, initial, estimate, action, rules);
  else result = yield* carryTilt(c, initial, estimate, action, rules);
  const [margin, info] = result;
  return { task, success: margin > 0, margin, info };
}

function* pushToTarget(c, initial, estimate, action, rules) {
  const env = c.env, d = c.d;
  const [speed, duration, offset] = action;
  yield* push(c, estimate, offset, speed * duration, duration, true);
  const p = vec3(d.xpos, env.obj);
  const error = Math.hypot(p[0] - initial[0] - rules.target_dist, p[1] - initial[1]);
  const yaw = Math.abs(Math.atan2(d.xmat[9 * env.obj + 3], d.xmat[9 * env.obj]));
  return [Math.min(1 - error / rules.pos_tol, 1 - yaw / rules.yaw_tol), { position_error: error, yaw }];
}

function bottom(c) {
  const env = c.env, R = mat3(c.d.xmat, env.obj), z = [R[6], R[7], R[8]];
  const radius = env.spec.type === "cylinder"
    ? env.size[0] * Math.hypot(z[0], z[1]) + env.size[2] * Math.abs(z[2])
    : env.size.reduce((s, v, k) => s + v * Math.abs(z[k]), 0);
  return c.d.xpos[3 * env.obj + 2] - radius;
}

function pinchSite(c, estimate, offset) {
  const env = c.env;
  if (env.spec.type === "cylinder") {
    const angle = offset / .032 * 1.55 - .30;
    c.roll_bias = angle;
    return add(estimate, [(env.size[1] - .0031) * Math.sin(angle), -(env.size[1] - .0031) * Math.cos(angle), -.005]);
  }
  return add(graspSite(env, estimate), [offset, 0, -.006]);
}

function* liftPlace(c, initial, estimate, action, rules, camera) {
  const env = c.env, d = c.d;
  const [effort, acceleration, offsetX] = action;
  const site = pinchSite(c, estimate, offsetX);
  yield* prepareGrasp(c, site, 3.2);
  c.effort(effort);
  const duration = .40;
  const strokeLength = acceleration * duration ** 2 * Math.sqrt(3) / 10;
  const offset = [-.045, .045, 0];
  const relative = () => mulT(mat3(d.site_xmat, env.site), sub(vec3(d.xpos, env.obj), vec3(d.site_xpos, env.site)));
  const reference = relative();
  const slip = [];
  const track = () => slip.push(norm(sub(relative(), reference)));
  c.observe = track;
  const start = vec3(d.site_xpos, env.site);
  const n = Math.max(1, pyRound(duration / c.dt));
  const torqueMode = c.enterTorqueMode(.18);
  try {
    for (let i = 0; i < n + Math.max(1, pyRound(.48 / c.dt)); i++) {
      const u = Math.min((i + 1) / n, 1);
      const goal = add(start, [0, 0, strokeLength * u ** 3 * (10 + u * (-15 + 6 * u))]);
      const jac = env.jacSite(d);
      const qv = Array.from(d.qvel.subarray(0, 4));
      const velocity = jac.map((row) => row.reduce((s, v, k) => s + v * qv[k], 0));
      const sitePos = vec3(d.site_xpos, env.site);
      const force = [1100, 1100, 65].map((g, k) => (goal[k] - sitePos[k]) * g - [58, 58, 18][k] * velocity[k]);
      force[2] += .22 * 9.81 + 18 * strokeLength * 30 * u ** 2 * (1 - u) ** 2 / duration;
      const torque = [0, 1, 2, 3].map((k) => jac.reduce((s, row, r) => s + row[k] * force[r], 0)
        + d.qfrc_bias[k] + env.nominal_damping[k] * qv[k]);
      const posture = 8 * (Math.PI / 2 - (d.qpos[1] + d.qpos[2] + d.qpos[3])) - .8 * (d.qvel[1] + d.qvel[2] + d.qvel[3]);
      for (let k = 1; k < 4; k++) torque[k] += posture;
      torqueMode.set(torque);
      c.step();
      track();
      yield;
    }
  } finally {
    torqueMode.restore();
  }
  const pickup = vec3(d.site_xpos, env.site);
  c.command = Array.from(d.qpos.subarray(0, 6));
  c.command[5] = -.13;
  const heights = [];
  c.observe = () => { track(); heights.push(bottom(c)); };
  yield* c.move(.46, add(pickup, offset));
  yield* c.move(.12);
  c.observe = track;
  const lower = sub(add(pickup, offset), [0, 0, .045]);
  const seen = camera.estimate();
  lower[0] += estimate[0] + offset[0] - seen[0];
  lower[1] += estimate[1] + offset[1] - seen[1];
  yield* c.move(.40, lower);
  yield* c.move(.10);
  const release = bottom(c);
  c.observe = null;
  c.effort(3.35);
  yield* c.move(.22, null, 1.45);
  const placedAt = d.time;
  yield* c.move(.26, add(pickup, offset));
  yield* c.move(.18);
  const error = norm(sub(sub(vec3(d.xpos, env.obj), initial), offset));
  const upright = d.xmat[9 * env.obj + 8];
  const minimumUpright = Math.cos(.6);
  const margin = Math.min((upright - minimumUpright) / (1 - minimumUpright), 1 - error / rules.place_tol,
    Math.min(...heights) / .014 - 1, 1 - Math.max(...slip) / .025, 1 - release / .008, 1 - placedAt / rules.time_limit);
  return [margin, { position_error: error, clearance: Math.min(...heights), release_height: release,
    elapsed: placedAt, slip: Math.max(...slip), upright_cosine: upright }];
}

function* carryTilt(c, initial, estimate, action, rules) {
  const env = c.env, d = c.d, hand = env.hand;
  const [offset, duration, effort] = action;
  const site = pinchSite(c, estimate, offset);
  yield* prepareGrasp(c, site, 2.5);
  c.effort(effort);
  const up = add(site, [-.014, 0, .050]);
  // R_hand^T R_obj, row-major.
  const relative = () => {
    const H = mat3(d.xmat, hand), O = mat3(d.xmat, env.obj);
    const out = [];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out.push(H[i] * O[j] + H[3 + i] * O[3 + j] + H[6 + i] * O[6 + j]);
    return out;
  };
  const reference = relative();
  const local = () => mulT(mat3(d.xmat, hand), sub(vec3(d.xpos, env.obj), vec3(d.xpos, hand)));
  const handToObject = local();
  const O0 = mat3(d.xmat, env.obj), startAxis = [O0[2], O0[5], O0[8]];
  const slips = [], translations = [], torques = [];
  let heights = [];
  c.observe = () => {
    const R = relative();
    const cosAngle = (reference.reduce((s, v, k) => s + v * R[k], 0) - 1) / 2;
    slips.push(Math.acos(clip(cosAngle, -1, 1)));
    translations.push(norm(sub(local(), handToObject)));
    torques.push(Math.abs(d.actuator_force[3]));
    heights.push(d.xpos[3 * env.obj + 2] - initial[2]);
  };
  yield* c.move(.42, up);
  yield* c.move(.36);
  heights.length = 0;
  yield* c.move(Math.abs(duration), add(up, [-.016, .018, 0]), null, Math.sign(duration) * (rules.tilt_angle + .04));
  yield* c.move(.36);
  const O = mat3(d.xmat, env.obj);
  const tilt = Math.acos(clip(startAxis[0] * O[2] + startAxis[1] * O[5] + startAxis[2] * O[8], -1, 1));
  const margin = Math.min(1 - Math.max(...slips) / rules.max_slip_rot, Math.min(...heights) / .020 - 1,
    1 - Math.max(...translations) / .025, (tilt + .06) / rules.tilt_angle - 1);
  return [margin, { slip_rot: Math.max(...slips), tilt, clearance: Math.min(...heights), slip_dist: Math.max(...translations) }];
}

// Run a generator to completion without drawing.
export function finish(gen) {
  let r;
  while (!(r = gen.next()).done);
  return r.value;
}
