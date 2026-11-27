"""Compare CPU and grouped reference rollouts with chunks splitting repeats."""
import numpy as np

from probing import batched_backend as backend
from probing.library.build import build
from probing.types import Theta, load_config


def test_two_objects(monkeypatch):
    # Exercise every primitive with two actions per task to bound simulation time.
    full_table = backend.action_table
    monkeypatch.setattr(backend, "action_table", lambda t, cfg: full_table(t, cfg)[:2])
    objects = [Theta(.14, .35, .001, .004), Theta(.21, .55, .002, -.001)]
    a, b = [build(objects, load_config(), np.random.default_rng(223), n_noise_repeats=2,
                  task_repeats=2, backend=name, batch_size=3) for name in ("cpu", "reference")]
    for key in ("feat", "var", "sigma", "actions", "success"):
        for name, values in getattr(a, key).items():
            np.testing.assert_array_equal(values, getattr(b, key)[name])
    np.testing.assert_array_equal(a.theta, b.theta)
    np.testing.assert_array_equal(a.shape, b.shape)


def test_gpu_dispatch_and_chunk_invariance(monkeypatch):
    import sys
    from types import SimpleNamespace
    from probing.types import ProbeResult, TaskResult

    calls = []
    def probes(probe, shape, thetas, seeds, cfg, noise, backend):
        assert noise and seeds.dtype == np.uint64
        calls.append((backend, len(thetas)))
        return [ProbeResult(probe, np.array([theta[0], np.random.default_rng(seed).random()]),
                            np.empty(0), 1) for theta, seed in zip(thetas, seeds)]
    def tasks(task, shape, thetas, actions, seeds, cfg, backend):
        calls.append((backend, len(thetas)))
        return [TaskResult(task, action, bool(seed % np.uint64(2)), 0.)
                for action, seed in zip(actions, seeds)]

    monkeypatch.setitem(sys.modules, "probing.gpu", SimpleNamespace(run_probes=probes, run_tasks=tasks))
    objects = [Theta(.14, .35, .001, .004), Theta(.21, .55, .002, -.001, "bottle")]
    def library(name, size):
        return build(objects, load_config(), np.random.default_rng(42), n_noise_repeats=3,
                     task_repeats=2, backend=name, batch_size=size)
    first = library("gpu", 11)
    assert max(n for name, n in calls if name == "gpu") == 11
    second = library("warp_cpu", 32)
    assert max(n for name, n in calls if name == "warp_cpu") == 32
    for key in ("feat", "var", "sigma", "success"):
        for name, values in getattr(first, key).items():
            np.testing.assert_array_equal(values, getattr(second, key)[name])


def test_seed_only_reference(monkeypatch):
    def draw(probe, obj, rng, cfg, noise):
        return (obj.shape, rng.random(), noise)

    monkeypatch.setattr(backend, "scalar_probe", draw)
    seeds = np.array([2**64 - 1, 4], dtype=np.uint64)
    theta = np.ones((2, 4))
    expected = [("box", np.random.default_rng(int(s)).random(), False) for s in seeds]
    assert backend.run_probes("tilt", "box", theta, seeds, {}, False, "reference") == expected
