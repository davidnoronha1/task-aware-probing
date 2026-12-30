// Port of probing/belief/particle.py, probing/selection.py and probing/planner.py.
import { PROBES } from "./sim.js";

export const ACT = "act";

// Library tables: theta (N x 4), feat[p] (N x F), sigma[p], success[t] (N x A), actions[t].
export async function loadLibrary(base) {
  const meta = await (await fetch(base + "library.json")).json();
  const buffer = await (await fetch(base + "library.bin")).arrayBuffer();
  const floats = new Float32Array(buffer);
  const take = (k) => floats.subarray(k.offset, k.offset + k.rows * k.cols);
  const lib = { n: meta.n, meta, theta: take(meta.theta), feat: {}, sigma: meta.sigma, success: {}, actions: meta.actions,
    dim: {}, nact: {} };
  for (const p of PROBES) { lib.feat[p] = take(meta.feat[p]); lib.dim[p] = meta.feat[p].cols; }
  for (const t in meta.success) { lib.success[t] = take(meta.success[t]); lib.nact[t] = meta.success[t].cols; }
  lib.cells = gridIds(lib, meta.prior);
  return lib;
}

function gridIds(lib, prior, bins = 6) {
  const keys = ["mass", "friction", "com_x", "com_y"];
  const flat = new Array(lib.n);
  for (let i = 0; i < lib.n; i++) {
    let id = 0;
    keys.forEach((k, j) => {
      const [lo, hi] = prior[k];
      const c = Math.min(bins - 1, Math.max(0, Math.floor(bins * (lib.theta[4 * i + j] - lo) / (hi - lo))));
      id = id * bins + c;
    });
    flat[i] = id;
  }
  const unique = [...new Set(flat)].sort((a, b) => a - b), index = new Map(unique.map((v, k) => [v, k]));
  return { ids: Int32Array.from(flat, (v) => index.get(v)), n: unique.length };
}

function normaliseLog(score) {
  let max = -Infinity;
  for (const v of score) if (v > max) max = v;
  let total = 0;
  for (let i = 0; i < score.length; i++) { score[i] -= max; total += Math.exp(score[i]); }
  const lse = Math.log(total);
  for (let i = 0; i < score.length; i++) score[i] -= lse;
  return score;
}

function logPosterior(logPrior, y, feat, sigma) {
  const F = sigma.length, out = new Float64Array(logPrior.length);
  for (let i = 0; i < logPrior.length; i++) {
    let s = 0;
    for (let k = 0; k < F; k++) { const r = (y[k] - feat[i * F + k]) / Math.max(sigma[k], 1e-12); s += r * r; }
    out[i] = logPrior[i] - .5 * s;
  }
  return normaliseLog(out);
}

export class Belief {
  constructor(lib) {
    this.lib = lib;
    this.logw = new Float64Array(lib.n).fill(-Math.log(lib.n));
    this.weights = new Float64Array(lib.n).fill(1 / lib.n);
  }

  update(probe, features) {
    this.logw = logPosterior(this.logw, features, this.lib.feat[probe], this.lib.sigma[probe]);
    this.weights = this.logw.map(Math.exp);
  }

  mean() {
    const m = [0, 0, 0, 0];
    for (let i = 0; i < this.lib.n; i++) for (let j = 0; j < 4; j++) m[j] += this.weights[i] * this.lib.theta[4 * i + j];
    return m;
  }

  ess() { return 1 / this.weights.reduce((s, w) => s + w * w, 0); }
}

export function actionValues(weights, lib, task) {
  const A = lib.nact[task], table = lib.success[task], v = new Float64Array(A);
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i];
    if (w < 1e-14) continue;
    for (let a = 0; a < A; a++) v[a] += w * table[i * A + a];
  }
  return v;
}

export function plan(belief, lib, task) {
  const v = actionValues(belief.weights, lib, task);
  let best = 0;
  for (let a = 1; a < v.length; a++) if (v[a] > v[best]) best = a;
  return { action: best, value: v[best], values: v };
}

function entropy(weights, cells) {
  const mass = new Float64Array(cells.n);
  for (let i = 0; i < weights.length; i++) mass[cells.ids[i]] += weights[i];
  let h = 0;
  for (const m of mass) if (m > 0) h -= m * Math.log(m);
  return h;
}

// Posterior-predictive samples: draw an object from the belief, simulate its noisy
// features from the library, and return the resulting posterior weights.
function predict(weights, logw, lib, probe, m, rng) {
  const feat = lib.feat[probe], sigma = lib.sigma[probe], F = sigma.length;
  const cdf = new Float64Array(weights.length);
  let acc = 0;
  for (let i = 0; i < weights.length; i++) { acc += weights[i]; cdf[i] = acc; }
  cdf[cdf.length - 1] = 1;
  const out = [];
  for (let s = 0; s < m; s++) {
    const u = rng.random();
    let lo = 0, hi = cdf.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] > u) hi = mid; else lo = mid + 1; }
    const y = Array.from({ length: F }, (_, k) => feat[lo * F + k] + rng.normal() * sigma[k]);
    out.push(logPosterior(logw, y, feat, sigma).map(Math.exp));
  }
  return out;
}

export class Selector {
  constructor(name, cfg, penalty = .08, m = 16) {
    this.name = name; this.penalty = penalty; this.m = m;
    this.cost = Object.fromEntries(PROBES.map((p) => [p, cfg.probes[p].cost]));
    this.maxCost = cfg.budget.max_cost; this.maxProbes = cfg.budget.max_probes;
  }

  available(spent, n) {
    return PROBES.filter((p) => n < this.maxProbes && spent + this.cost[p] <= this.maxCost + 1e-12);
  }

  value(weights, lib, task) {
    if (this.name === "info_gain") return -entropy(weights, lib.cells);
    const v = actionValues(weights, lib, task);
    return Math.max(...v);
  }

  // Expected gross gain of each affordable probe (success probability or nats).
  scores(belief, lib, task, spent, n, rng) {
    const base = this.value(belief.weights, lib, task), gains = {};
    for (const p of this.available(spent, n)) {
      const post = predict(belief.weights, belief.logw, lib, p, this.m, rng);
      gains[p] = post.reduce((s, w) => s + this.value(w, lib, task), 0) / post.length - base;
    }
    return gains;
  }

  choose(belief, lib, task, spent, n, rng) {
    const probes = this.available(spent, n);
    if (!probes.length || this.name === "none") return { choice: ACT, gains: {}, net: {} };
    if (this.name === "random") return { choice: probes[rng.int(probes.length)], gains: {}, net: {} };
    const gains = this.scores(belief, lib, task, spent, n, rng);
    const net = Object.fromEntries(Object.entries(gains).map(([p, g]) => [p, g - this.penalty * this.cost[p]]));
    let best = ACT, bestNet = 1e-12;
    for (const [p, v] of Object.entries(net)) if (v > bestNet) { best = p; bestNet = v; }
    return { choice: best, gains, net };
  }
}
