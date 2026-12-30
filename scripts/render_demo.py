"""Render selected nominal-world comparisons. Run with .venv/bin/python scripts/render_demo.py."""
import argparse
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# The GL binding is chosen at import time. Test it in a fresh process.
if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", LP_NUM_THREADS="2",
                      TMPDIR=os.environ.get("TMPDIR", "/tmp"))
    for backend in ("egl", "osmesa"):
        os.environ["MUJOCO_GL"] = backend
        check = subprocess.run([sys.executable, "-c", "import mujoco as m; "
                                "r=m.Renderer(m.MjModel.from_xml_string('<mujoco/>'),32,32); "
                                "r.close()"], capture_output=True)
        if check.returncode == 0:
            break
        print(check.stderr.decode(), file=sys.stderr)
    else:
        raise SystemExit("Neither EGL nor OSMesa could initialize an offscreen renderer.")

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from probing.belief.particle import ParticleBelief
from probing.library.store import Library
from probing.planner import plan
from probing.selection import Selector
from probing.sim.probes import run_probe
from probing.sim.render import capture_poses
from probing.sim.scene import Env, make_env
from probing.sim.tasks import action_table, run_task
from probing.types import ACT, ROOT, TASKS, TaskResult, Theta, load_config

FPS = 30
LABELS = ("Empty", "Full", "Side-weighted")
TITLES = ("Lift and place", "Push to target", "Carry and tilt")


@dataclass
class Stage:
    name: str
    poses: list[np.ndarray]
    mean: np.ndarray


@dataclass
class Episode:
    probes: list[Stage]
    attempt: Stage
    result: TaskResult


def episode(task: str, theta: Theta, seed: int, lib: Library, cfg: dict,
            aware: bool, capture: bool = False) -> Episode:
    """Use independent selection, sensor and paired task reset streams."""
    decision, sensor, execution = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    belief = ParticleBelief(lib)
    selector = Selector("task_aware" if aware else "none", cfg, penalty=.08)
    probes = []
    spent = 0.
    record = capture_poses if capture else lambda: nullcontext([])
    while True:
        p = selector.choose(belief, task, lib, spent, len(probes), decision)
        if p == ACT:
            break
        with record() as poses:
            obs = run_probe(p, theta, sensor, cfg)
        probes.append(Stage(p, poses, belief.mean()))
        spent += obs.cost
        belief.update(p, obs)
    action, _ = plan(belief, task, lib)
    with record() as poses:
        result = run_task(task, action, theta, execution, cfg)
    return Episode(probes, Stage(task, poses, belief.mean()), result)


def select_examples(lib: Library, cfg: dict) -> Iterator[tuple[str, Theta, dict]]:
    """Search paired seeds per task while keeping shell and friction identical."""
    payloads = ((.055, 0., 0.), (.42, .004, -.005), (.30, -.022, -.012))
    for label, (mass, x, y) in zip(LABELS, payloads):
        theta = Theta(mass, .55, x, y, "bottle")
        seeds = {}
        for task in TASKS:
            # The centred light bottle is already easy to carry with the prior.
            # Keep a successful control in case there is no reversal in the search.
            control_seed = None
            for seed in range(200):
                left = episode(task, theta, seed, lib, cfg, False)
                if left.result.success and control_seed is not None:
                    continue
                right = episode(task, theta, seed, lib, cfg, True)
                if right.result.success and right.probes:
                    if not left.result.success:
                        seeds[task] = seed
                        break
                    control_seed = seed
            else:
                if control_seed is None:
                    raise RuntimeError(f"No successful probed episode for {label} / {task}")
                seeds[task] = control_seed
        print(label, theta, seeds, flush=True)
        yield label, theta, seeds


class Camera:
    """Replay the captured joint poses in separate MuJoCo data."""
    def __init__(self, env: Env):
        self.model = env.model
        self.data = mj.MjData(self.model)
        self.target_radius = .03
        self.renderer = mj.Renderer(self.model, height=230, width=318)
        self.camera = mj.MjvCamera()
        self.camera.lookat[:] = [.155, 0., .145]
        self.camera.distance = .59
        self.camera.azimuth = 103.
        self.camera.elevation = -18.

    def frame(self, pose: np.ndarray, target: np.ndarray | None = None) -> Image.Image:
        self.data.qpos[:] = pose
        mj.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera)
        light = self.renderer.scene.lights[0]
        light.ambient[:] = .39
        light.diffuse[:] = .72
        if target is not None:
            scene = self.renderer.scene
            marker = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(marker, mj.mjtGeom.mjGEOM_CYLINDER, np.array([self.target_radius, .0004, 0.]),
                            target, np.eye(3).ravel(), np.array([.40, .90, .64, .58], np.float32))
            scene.ngeom += 1
        return Image.fromarray(self.renderer.render())

    def close(self) -> None:
        self.renderer.close()


@lru_cache()
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def write(draw, xy, value, size=15, color="#edf4f5", bold=False):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor="lt")


def action_text(task: str, a: np.ndarray) -> str:
    if task == "lift_place":
        return f"{a[0]:g} Nm grip · {a[1]:g} m/s² · {a[2]*1000:+.0f} mm"
    if task == "push_to_target":
        return f"{a[0]:g} m/s · {a[1]:g} s · {a[2]*1000:+.0f} mm"
    return f"{a[0]*1000:+.0f} mm grasp · {a[1]:+g} s · {a[2]:g} Nm"


NAMES = {"small_lift": "lift", "tilt": "tilt", "offcentre_push": "offset push",
         "centre_push": "centre push"}


def compose(task, label, theta, panels):
    """Compose a 640 by 480 paired frame, updating each estimate after observation."""
    im = Image.new("RGB", (640, 480), "#101c26")
    d = ImageDraw.Draw(im)
    write(d, (12, 9), TITLES[TASKS.index(task)], 22, bold=True)
    write(d, (12, 38), f"{label} bottle   /   {theta.mass*1000:.0f} g   /   hidden weight at "
          f"({theta.com_x*1000:+.0f}, {theta.com_y*1000:+.0f}) mm", 15)
    for i, (picture, phase, mean, history, action, outcome) in enumerate(panels):
        x = 321*i
        accent = "#8fdbeb" if i else "#c5cdd2"
        write(d, (x+12, 67), ("Prior only", "Task-aware probing")[i], 17, accent, True)
        im.paste(picture, (x, 94))
        write(d, (x+12, 332), phase, 17, accent, True)
        line = "Probes   " + (" › ".join(history) or "none")
        size = 13
        while font(size).getlength(line) > 297:
            size -= 1
        write(d, (x+12, 358), line, size)
        write(d, (x+12, 379), f"Mean   {mean[0]*1000:.0f} g   ·   CoM "
              f"({mean[2]*1000:+.0f}, {mean[3]*1000:+.0f}) mm", 14)
        write(d, (x+12, 401), action, 14)
        if outcome:
            won, measurement = outcome
            write(d, (x+12, 423), "SUCCESS" if won else "FAILURE", 15,
                  "#93edba" if won else "#ffae99", True)
            write(d, (x+105, 424), measurement, 14)
    d.line((0, 449, 640, 449), fill="#40535d")
    write(d, (12, 458), "Examples selected for contrast   ·   Matched task seeds   ·   Accelerated playback", 14)
    return im


def render_pair(camera, task, label, theta, sides, lib, rules, writer):
    """Align task attempts after the observed probe sequence; hold the final scores."""
    left, right = sides
    targets = [None, None]
    if task == "push_to_target":
        # World xy of the simulator's scored goal, with the 30 mm position tolerance.
        camera.target_radius = rules["pos_tol"]
        targets = [np.r_[e.attempt.poses[0][6:8] + [rules["target_dist"], 0.], .0006] for e in sides]
    def measurement(result: TaskResult) -> str:
        """Show the final score criterion that best explains this pair."""
        if task == "carry_tilt":
            return f"Grip slip {np.degrees(result.info['slip_rot']):.1f}° / {np.degrees(rules['max_slip_rot']):.1f}°"
        if task == "push_to_target" and left.result.info["yaw"] > rules["yaw_tol"]:
            return f"Yaw {np.degrees(result.info['yaw']):.1f}° / {np.degrees(rules['yaw_tol']):.1f}°"
        limit = rules["place_tol"] if task == "lift_place" else rules["pos_tol"]
        return f"Error {1000*result.info['position_error']:.0f} / {1000*limit:.0f} mm"

    initial = camera.frame(left.attempt.poses[0], targets[0])
    history = []
    left_action, right_action = [f"A{e.result.action_index}   " +
                                action_text(task, lib.actions[task][e.result.action_index])
                                for e in sides]
    waiting = (initial, "Ready to act", left.attempt.mean, [], left_action, "")
    n_probe = 96
    for j, stage in enumerate(right.probes):
        history.append(NAMES[stage.name])
        count = (j+1)*n_probe//len(right.probes) - j*n_probe//len(right.probes)
        for k in np.linspace(0, len(stage.poses)-1, count).astype(int):
            panel = (camera.frame(stage.poses[k]), "Probe  /  " + NAMES[stage.name], stage.mean,
                     history, "Choosing action…", "")
            writer.send(compose(task, label, theta, (waiting, panel)).tobytes())
    for t in range(66):
        panels = []
        for e, probes, action, target in zip(sides, ([], history), (left_action, right_action), targets):
            poses = e.attempt.poses
            frame = camera.frame(poses[round(t / 65 * (len(poses)-1))], target)
            phase = "Push to green target" if target is not None else "Task attempt"
            panels.append((frame, phase, e.attempt.mean, probes, action, ""))
        writer.send(compose(task, label, theta, panels).tobytes())
        if t == 65:
            scored = [(*p[:-1], (e.result.success, measurement(e.result))) for p, e in zip(panels, sides)]
            summary = compose(task, label, theta, scored)
    for _ in range(36):
        writer.send(summary.tobytes())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/demo"))
    parser.add_argument("--library", type=Path, default=ROOT / "results/libraries/bottle_train.npz",
                        help="Training library containing bottle objects (scripts/build_library.py)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    library_path = args.library
    all_shapes = Library.load(library_path)
    lib = all_shapes.subset(all_shapes.shape == "bottle")
    for task in TASKS:
        np.testing.assert_array_equal(action_table(task, cfg), lib.actions[task])
    examples = list(select_examples(lib, cfg))
    grid = Image.new("RGB", (3*640, 3*480))
    camera = Camera(make_env("bottle", cfg))
    records = []
    try:
        for col, task in enumerate(TASKS):
            writer = imageio_ffmpeg.write_frames(str(args.out/f"{task}.mp4"), (640, 480), fps=FPS,
                                                  codec="libx264", output_params=["-threads", "1"])
            writer.send(None)
            try:
                for row, (label, theta, seeds) in enumerate(examples):
                    seed = seeds[task]
                    sides = [episode(task, theta, seed, lib, cfg, aware, capture=True)
                             for aware in (False, True)]
                    if not sides[1].result.success or not sides[1].probes:
                        raise RuntimeError("Captured episode disagrees with selected contrast")
                    still = render_pair(camera, task, label, theta, sides, lib, cfg["tasks"][task], writer)
                    grid.paste(still, (col*640, row*480))
                    records.append(dict(task=task, bottle=label, theta=theta.vec().tolist(), seed=seed,
                                        probes=[s.name for s in sides[1].probes],
                                        actions=[s.result.action_index for s in sides],
                                        success=[s.result.success for s in sides],
                                        margins=[s.result.margin for s in sides]))
            finally:
                writer.close()
            print("Rendered", task, flush=True)
    finally:
        camera.close()
    grid.save(args.out/"comparison_grid.png")
    (args.out/"episodes.json").write_text(json.dumps(dict(backend=os.environ["MUJOCO_GL"],
        library=lib.meta, library_sha256=hashlib.sha256(library_path.read_bytes()).hexdigest(),
        shape="bottle", particles=len(lib.theta), penalty=.08, world="nominal",
        selection="First paired prior failure and task-aware success in seeds 0–199; "
                  "first paired success if no reversal.", examples=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
