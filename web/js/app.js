import load from "@mujoco/mujoco";
import { Env, PROBES, runProbe, runTask } from "./sim.js";
import { ACT, Belief, Selector, loadLibrary, plan } from "./decide.js";
import { Rng } from "./rng.js";
import { View } from "./view.js";

const $ = (id) => document.getElementById(id);
const PRESETS = [
  { name: "Empty", mass: .055, friction: .55, com_x: 0, com_y: 0 },
  { name: "Full", mass: .42, friction: .55, com_x: .004, com_y: -.005 },
  { name: "Side-weighted", mass: .30, friction: .55, com_x: -.022, com_y: -.012 },
];
const PROBE_NAMES = { small_lift: "Lift", centre_push: "Centre push", offcentre_push: "Offset push", tilt: "Tilt" };
const TASK_NAMES = { lift_place: "Lift & place", push_to_target: "Push to target", carry_tilt: "Carry & tilt" };
const TASK_NOTES = {
  lift_place: "Pick the bottle up, move it 64 mm diagonally and set it down upright. Grip force and lift speed depend on mass and where the weight sits.",
  push_to_target: "Push the bottle 80 mm to the green ring without spinning it more than 15°. Push speed and duration depend on friction and mass.",
  carry_tilt: "Grasp, lift and tilt the bottle 30° without it rotating in the grip. The grasp point must suit the off-centre weight.",
};
const POLICY_NOTES = {
  task_aware: "Scores each probe by how much it is expected to raise the chance of success at this task, minus 0.08 × its cost. Stops when nothing is worth it.",
  info_gain: "Scores each probe by how much it is expected to shrink uncertainty about the bottle in general (entropy, in nats), minus 0.08 × its cost.",
  none: "Acts straight away using the prior over all bottles.",
  random: "Runs random affordable probes until the budget (4 probes or cost 4) runs out.",
};
const ACTION_TEXT = {
  lift_place: (a) => `grip ${a[0]} Nm · lift ${a[1]} m/s² · grasp ${(a[2] * 1000).toFixed(0)} mm`,
  push_to_target: (a) => `speed ${a[0]} m/s · ${a[1]} s · face offset ${(a[2] * 1000).toFixed(0)} mm`,
  carry_tilt: (a) => `grasp ${(a[0] * 1000).toFixed(0)} mm · tilt ${a[1] > 0 ? "forward" : "back"} ${Math.abs(a[1])} s · grip ${a[2]} Nm`,
};
const state = { task: "lift_place", policy: "task_aware", speed: 1, preset: "0", running: null };

function segmented(id, key, after) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    for (const x of $(id).children) x.classList.toggle("on", x === b);
    state[key] = b.dataset.v;
    after?.(b.dataset.v);
  });
}

function theta() {
  return { mass: $("mass").value / 1000, friction: +$("fric").value, com_x: $("cx").value / 1000, com_y: $("cy").value / 1000 };
}

function setSliders(t) {
  $("mass").value = Math.round(t.mass * 1000);
  $("fric").value = t.friction;
  $("cx").value = Math.round(t.com_x * 1000);
  $("cy").value = Math.round(t.com_y * 1000);
  sliderText();
}

function sliderText() {
  const t = theta();
  $("massOut").textContent = `${(t.mass * 1000).toFixed(0)} g`;
  $("fricOut").textContent = t.friction.toFixed(2);
  $("cxOut").textContent = `${(t.com_x * 1000).toFixed(0)} mm`;
  $("cyOut").textContent = `${(t.com_y * 1000).toFixed(0)} mm`;
}

function bottleLabel() {
  return state.preset === "custom" || state.preset === "r" ? "custom" : PRESETS[+state.preset].name;
}

// ---- belief charts -------------------------------------------------------
function chart(id, draw) {
  const c = $(id), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  draw(g, c.width, c.height);
}

function histogram(id, lib, weights, col, lo, hi, truth, scale, unit) {
  const bins = 30, mass = new Float64Array(bins);
  for (let i = 0; i < lib.n; i++) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor(bins * (lib.theta[4 * i + col] - lo) / (hi - lo))));
    mass[b] += weights[i];
  }
  const peak = Math.max(...mass, 1e-9);
  chart(id, (g, w, h) => {
    const bw = (w - 8) / bins;
    for (let b = 0; b < bins; b++) {
      const bh = (h - 18) * mass[b] / peak;
      g.fillStyle = "#8fdbeb";
      g.fillRect(4 + b * bw + 1, h - 14 - bh, bw - 2, bh);
    }
    const x = 4 + (w - 8) * (truth - lo) / (hi - lo);
    g.strokeStyle = "#f2b35b"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h - 14); g.stroke();
    g.fillStyle = "#8fa2aa"; g.font = "10px sans-serif"; g.textAlign = "left";
    g.fillText(`${(lo * scale).toFixed(scale > 1 ? 0 : 1)}${unit}`, 2, h - 2);
    g.textAlign = "right"; g.fillText(`${(hi * scale).toFixed(scale > 1 ? 0 : 1)}${unit}`, w - 2, h - 2);
  });
}

function comChart(lib, weights, truth) {
  chart("comChart", (g, w, h) => {
    // Bottle footprint, 28 mm radius, drawn to scale; x to the right, y up.
    const s = (h - 10) / (2 * .03), cx = w / 2, cy = h / 2;
    g.strokeStyle = "#3b525e"; g.lineWidth = 1;
    g.beginPath(); g.arc(cx, cy, .028 * s, 0, 2 * Math.PI); g.stroke();
    const peak = Math.max(...weights);
    for (let i = 0; i < lib.n; i++) {
      const a = weights[i] / peak;
      if (a < .02) continue;
      g.fillStyle = `rgba(143,219,235,${Math.min(1, .15 + a)})`;
      g.beginPath(); g.arc(cx + lib.theta[4 * i + 2] * s, cy - lib.theta[4 * i + 3] * s, 1.5 + 2.5 * a, 0, 2 * Math.PI); g.fill();
    }
    const tx = cx + truth.com_x * s, ty = cy - truth.com_y * s;
    g.strokeStyle = "#f2b35b"; g.lineWidth = 2;
    g.beginPath(); g.moveTo(tx - 6, ty); g.lineTo(tx + 6, ty); g.moveTo(tx, ty - 6); g.lineTo(tx, ty + 6); g.stroke();
  });
}

function drawBelief(lib, belief, truth) {
  const prior = lib.meta.prior, m = belief.mean();
  histogram("massChart", lib, belief.weights, 0, prior.mass[0], prior.mass[1], truth.mass, 1000, " g");
  histogram("fricChart", lib, belief.weights, 1, prior.friction[0], prior.friction[1], truth.friction, 1, "");
  comChart(lib, belief.weights, truth);
  $("massEst").textContent = `est. ${(m[0] * 1000).toFixed(0)} g`;
  $("fricEst").textContent = `est. ${m[1].toFixed(2)}`;
  $("comEst").textContent = `est. (${(m[2] * 1000).toFixed(0)}, ${(m[3] * 1000).toFixed(0)}) mm`;
}

// ---- decision trace ------------------------------------------------------
function traceDecision(step, decision, selector, spent) {
  const li = document.createElement("li");
  const info = state.policy === "info_gain";
  const fmt = (v) => info ? `${v >= 0 ? "+" : ""}${v.toFixed(2)}` : `${v >= 0 ? "+" : ""}${(100 * v).toFixed(1)}`;
  if (state.policy === "none") li.innerHTML = "No probing, so act on the prior.";
  else if (state.policy === "random") {
    li.innerHTML = decision.choice === ACT ? "Budget exhausted, so act." : `Random pick: <b>${PROBE_NAMES[decision.choice]}</b>`;
  } else {
    const rows = PROBES.map((p) => {
      if (!(p in decision.net)) return `<span class="muted">${PROBE_NAMES[p]}</span><span class="muted">over budget</span><span></span>`;
      const v = decision.net[p], span = info ? .6 : .25;
      const width = Math.min(50, 50 * Math.abs(v) / span);
      const bar = v >= 0 ? `<i class="pos" style="left:50%;width:${width}%"></i>` : `<i style="left:${50 - width}%;width:${width}%"></i>`;
      return `<span class="${p === decision.choice ? "chosen" : ""}">${PROBE_NAMES[p]}</span>` +
        `<span class="bar">${bar}<span class="zero" style="left:50%"></span></span><span class="num">${fmt(v)}</span>`;
    }).join("");
    const head = decision.choice === ACT
      ? `<b>Stop</b>: no probe is worth its cost (spent ${spent.toFixed(1)}).`
      : `Run <b>${PROBE_NAMES[decision.choice]}</b>, the best net value of information.`;
    li.innerHTML = `${head}<div class="bars">${rows}</div><div class="muted" style="font-size:11px;margin-top:2px">` +
      (info ? "Net value = expected entropy reduction (nats) − 0.08 × probe cost"
        : "Net value = expected gain in success (percentage points) − 8 × probe cost") + "</div>";
  }
  $("trace").append(li);
  return li;
}

// ---- animation -----------------------------------------------------------
function animate(env, view, gen, label, run) {
  return new Promise((resolve, reject) => {
    $("phase").textContent = label;
    let carry = 0, last = performance.now();
    const frame = (now) => {
      if (run.cancelled) { gen.return(); reject(new Error("cancelled")); return; }
      const dt = Math.min(.1, (now - last) / 1000);
      last = now;
      let ticks;
      if (state.speed === "0") ticks = Infinity;
      else { carry += dt * +state.speed / .02; ticks = Math.floor(carry); carry -= ticks; }
      let r = { done: false };
      const until = performance.now() + 30;
      for (let k = 0; k < ticks && !r.done; k++) {
        r = gen.next();
        if (ticks === Infinity && performance.now() > until) break;
      }
      view.draw(env.data);
      $("clock").textContent = `t = ${env.data.time.toFixed(2)} s (sim)`;
      if (r.done) resolve(r.value);
      else requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  });
}

async function episode(ctx) {
  const { env, view, lib, cfg } = ctx;
  if (state.running) state.running.cancelled = true;
  const run = { cancelled: false };
  state.running = run;
  const truth = theta(), task = state.task, seed = +$("seed").value || 0;
  const decisionRng = new Rng(3 * seed + 1), sensorRng = new Rng(3 * seed + 2), taskRng = new Rng(3 * seed + 3);
  const belief = new Belief(lib), selector = new Selector(state.policy, cfg);
  view.setHidden(truth, cfg.shapes.bottle.shell_mass, $("reveal").checked, env.obj);
  view.showTarget(null);
  $("trace").innerHTML = "";
  drawBelief(lib, belief, truth);
  const probes = [];
  let spent = 0;
  try {
    for (;;) {
      $("phase").textContent = "Scoring probes…";
      await new Promise((r) => setTimeout(r, 30));
      const decision = selector.choose(belief, lib, task, spent, probes.length, decisionRng);
      traceDecision(probes.length, decision, selector, spent);
      if (decision.choice === ACT) break;
      const result = await animate(env, view, runProbe(env, cfg, decision.choice, truth, sensorRng),
        `Probe ${probes.length + 1}: ${PROBE_NAMES[decision.choice]}`, run);
      belief.update(decision.choice, result.features);
      probes.push(decision.choice);
      spent += result.cost;
      drawBelief(lib, belief, truth);
      if (state.speed !== "0") await new Promise((r) => setTimeout(r, 350));
    }
    const choice = plan(belief, lib, task), action = lib.actions[task][choice.action];
    const li = document.createElement("li");
    li.innerHTML = `Act: <b>${ACTION_TEXT[task](action)}</b><br><span class="muted">Predicted success ${(100 * choice.value).toFixed(0)}% under the current belief.</span>`;
    $("trace").append(li);
    const rules = cfg.tasks[task];
    const start = [env.model.body_pos[3 * env.obj], env.model.body_pos[3 * env.obj + 1]];
    if (task === "push_to_target") view.showTarget([start[0] + rules.target_dist, start[1]], rules.pos_tol);
    else if (task === "lift_place") view.showTarget([start[0] - .045, start[1] + .045], rules.place_tol);
    const outcome = await animate(env, view, runTask(env, cfg, task, action, truth, taskRng), `Task: ${TASK_NAMES[task]}`, run);
    const ok = outcome.success;
    $("phase").innerHTML = `<span class="outcome ${ok ? "ok" : "no"}">${ok ? "SUCCESS" : "FAILURE"}</span>`;
    const res = document.createElement("li");
    res.innerHTML = `<span class="outcome ${ok ? "ok" : "no"}">${ok ? "Success" : "Failure"}</span> <span class="muted">${detail(task, outcome, rules)}</span>`;
    $("trace").append(res);
    const row = document.createElement("tr");
    row.innerHTML = `<td>${TASK_NAMES[task]}</td><td>${bottleLabel()}</td><td>${{ task_aware: "Task-aware", info_gain: "Info gain", none: "None", random: "Random" }[state.policy]}</td>` +
      `<td>${probes.map((p) => PROBE_NAMES[p]).join(" › ") || "—"}</td><td>${(100 * choice.value).toFixed(0)}%</td>` +
      `<td class="outcome ${ok ? "ok" : "no"}">${ok ? "✓" : "✗"}</td>`;
    $("history").querySelector("tbody").prepend(row);
  } catch (e) {
    if (e.message !== "cancelled") { console.error(e); $("phase").textContent = "Error: " + e.message; }
  } finally {
    if (state.running === run) state.running = null;
  }
}

function detail(task, r, rules) {
  const i = r.info, deg = (x) => (x * 180 / Math.PI).toFixed(1);
  if (task === "push_to_target") return `ended ${(1000 * i.position_error).toFixed(0)} mm from the target (limit ${1000 * rules.pos_tol}), yaw ${deg(i.yaw)}° (limit ${deg(rules.yaw_tol)}°)`;
  if (task === "lift_place") return `placed ${(1000 * i.position_error).toFixed(0)} mm from the target (limit ${1000 * rules.place_tol}), grip slip ${(1000 * i.slip).toFixed(0)} mm, ${i.upright_cosine > Math.cos(.6) ? "upright" : "toppled"}`;
  return `rotated ${deg(i.slip_rot)}° in the grip (limit ${deg(rules.max_slip_rot)}°), tilt reached ${deg(i.tilt)}°`;
}

async function main() {
  segmented("task", "task", (v) => { $("taskNote").textContent = TASK_NOTES[v]; });
  segmented("policy", "policy", (v) => { $("policyNote").textContent = POLICY_NOTES[v]; });
  segmented("speed", "speed");
  $("taskNote").textContent = TASK_NOTES[state.task];
  $("policyNote").textContent = POLICY_NOTES[state.policy];
  setSliders(PRESETS[0]);
  $("preset").children[0].classList.add("on");

  const [mj, cfg, visual, visualBin, mjb, lib] = await Promise.all([
    load(), fetch("assets/config.json").then((r) => r.json()), fetch("assets/visual.json").then((r) => r.json()),
    fetch("assets/visual.bin").then((r) => r.arrayBuffer()), fetch("assets/bottle_scene.mjb").then((r) => r.arrayBuffer()),
    loadLibrary("assets/"),
  ]);
  const vfs = new mj.MjVFS();
  vfs.addBuffer("scene.mjb", new Uint8Array(mjb));
  const model = mj.MjModel.from_binary_path("scene.mjb", vfs);
  const env = new Env(mj, model, cfg.shapes.bottle, cfg.sim);
  const view = new View($("view"), model, visual, visualBin);
  const ctx = { env, view, lib, cfg };
  const sync = () => {
    const t = theta();
    env.setTheta(t);
    env.reset(new Rng(0), false);
    view.setHidden(t, cfg.shapes.bottle.shell_mass, $("reveal").checked, env.obj);
    drawBelief(lib, new Belief(lib), t);
  };
  segmented("preset", "preset", (v) => {
    if (v === "r") {
      const r = new Rng(Date.now() % 100000), p = cfg.prior, u = (k) => p[k][0] + r.random() * (p[k][1] - p[k][0]);
      setSliders({ mass: Math.max(.05, u("mass")), friction: +u("friction").toFixed(2), com_x: u("com_x"), com_y: u("com_y") });
    } else setSliders(PRESETS[+v]);
    if (!state.running) sync();
  });
  for (const id of ["mass", "fric", "cx", "cy"]) {
    $(id).addEventListener("input", () => {
      sliderText();
      state.preset = "custom";
      for (const b of $("preset").children) b.classList.remove("on");
      if (!state.running) sync();
    });
  }
  $("reveal").addEventListener("change", () => view.setHidden(theta(), cfg.shapes.bottle.shell_mass, $("reveal").checked, env.obj));
  sync();
  const idle = () => { if (!state.running) view.draw(env.data); requestAnimationFrame(idle); };
  idle();
  $("phase").textContent = "Ready";
  $("go").disabled = false;
  $("go").addEventListener("click", () => episode(ctx));
}

main().catch((e) => { console.error(e); $("phase").textContent = "Failed to start: " + e.message; });
