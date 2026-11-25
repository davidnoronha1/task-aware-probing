"""Offscreen smoke test with exact trajectory/output regression checks."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from probing.sim.probes import run_probe
from probing.sim.render import capture_poses
from probing.sim.tasks import run_task
from probing.types import PROBES, TASKS, Theta, load_config


def test_capture_preserves_results():
    cfg = load_config()
    theta = Theta(.28, .55, .015, .01, "bottle")
    for probe in PROBES:
        plain = run_probe(probe, theta, np.random.default_rng(1), cfg)
        with capture_poses() as poses:
            captured = run_probe(probe, theta, np.random.default_rng(1), cfg)
        assert len(poses) > 10
        assert plain.info == captured.info
        np.testing.assert_array_equal(plain.features, captured.features)
        np.testing.assert_array_equal(plain.seq, captured.seq)
    for task in TASKS:
        plain = run_task(task, 0, theta, np.random.default_rng(2), cfg)
        with capture_poses() as poses:
            captured = run_task(task, 0, theta, np.random.default_rng(2), cfg)
        assert plain == captured
        assert len(poses) > 10


def test_render_frames():
    # The suite may already have imported a windowed MuJoCo binding.
    worker = """
from scripts.render_demo import Camera, Theta, capture_poses, load_config, make_env, np, run_probe
cfg = load_config()
with capture_poses() as poses:
    run_probe("tilt", Theta(.28, .55, .015, .01), np.random.default_rng(2), cfg)
camera = Camera(make_env("box", cfg))
try:
    frames = [np.asarray(camera.frame(poses[i])) for i in (0, len(poses)//2, -1)]
    assert all(f.shape == (230, 318, 3) and f.std() > 10 for f in frames)
    assert np.any(frames[0] != frames[1])
finally:
    camera.close()
"""
    errors = []
    for backend in ("egl", "osmesa"):
        proc = subprocess.run([sys.executable, "-c", worker], cwd=Path(__file__).resolve().parents[1],
                              env={**os.environ, "MUJOCO_GL": backend, "LP_NUM_THREADS": "2",
                                   "OPENBLAS_NUM_THREADS": "1"}, capture_output=True, text=True)
        if proc.returncode == 0:
            return
        errors.append(proc.stderr)
    raise AssertionError("\n".join(errors))
