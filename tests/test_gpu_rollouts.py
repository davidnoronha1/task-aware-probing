"""Check public batch semantics on actual controllers and the scalar oracle."""
import numpy as np
import pytest
import torch

from probing.gpu import run_probes, run_tasks
from probing.sim.probes import run_probe
from probing.sim.tasks import run_task
from probing.types import PROBES, TASKS, SEQ_CHANNELS, SEQ_LEN, Theta, load_config


@pytest.mark.parametrize("probe", PROBES)
def test_reference_probe(probe):
    cfg = load_config()
    theta = Theta(.21, .65, .015, -.003)
    got, = run_probes(probe, theta.shape, [theta.vec()], [723], cfg, backend="reference")
    expected = run_probe(probe, theta, np.random.default_rng(723), cfg)
    np.testing.assert_array_equal(got.seq, expected.seq)
    np.testing.assert_array_equal(got.features, expected.features)
    assert (got.cost, got.info) == (expected.cost, expected.info)


@pytest.mark.parametrize("task", TASKS)
def test_reference_task(task):
    cfg = load_config()
    theta = Theta(.25, .8, -.005, .007)
    actions = [32, 4]
    got = run_tasks(task, theta.shape, [theta.vec()]*2, actions, [6, 27], cfg, "reference")
    assert got == [run_task(task, i, theta, np.random.default_rng(seed), cfg)
                   for i, seed in zip(actions, (6, 27))]


@pytest.mark.parametrize("backend", ["warp_cpu", pytest.param("gpu", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable"))])
def test_mass_signal_and_repeated_object(backend):
    cfg = load_config()
    light = [.09, .7, 0., 0.]
    a, heavy, b = run_probes("small_lift", "box", [light, [.35, .7, 0., 0.], light],
                             [42]*3, cfg, backend=backend)
    assert a.seq.shape == (SEQ_LEN, SEQ_CHANNELS)
    assert a.features.shape == (3,)
    np.testing.assert_array_equal(a.features, b.features)
    np.testing.assert_array_equal(a.seq, b.seq)
    assert heavy.features[0] < a.features[0] - .2
    assert heavy.info["held_height_m"] > .015


@pytest.mark.parametrize("task,shape,actions", [
    ("push_to_target", "bottle", [6, 2, 6]),
    ("lift_place", "tall_box", [35, 2, 35]),
    ("carry_tilt", "box", [12, 15, 12]),
])
def test_warp_cpu_tasks(task, shape, actions):
    cfg = load_config()
    theta = [.22, .69, .007, -.005]
    got = run_tasks(task, shape, [theta]*3, actions, [4, 2, 4], cfg, "warp_cpu")
    assert [r.action_index for r in got] == actions
    for r in got:
        assert np.isfinite([r.margin, *r.info.values()]).all()
        assert r.success == (r.margin > 0)
    assert got[0] == got[2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
@pytest.mark.parametrize("probe,shape", [("centre_push", "bottle"),
                                        ("offcentre_push", "tall_box"), ("tilt", "tall_box")])
def test_cuda_gap_probes(probe, shape):
    cfg = load_config("reality_gap")
    theta = [[.21, .8, -.01, .005], [.31, .4, .02, -.006]]
    for result in run_probes(probe, shape, theta, [19, 27], cfg):
        assert result.probe == probe
        assert result.cost == cfg["probes"][probe]["cost"]
        assert result.seq.shape == (SEQ_LEN, SEQ_CHANNELS) and np.isfinite(result.seq).all()
        assert result.features.shape == (3,) and np.isfinite(result.features).all()


def test_batch_inputs():
    cfg = load_config()
    empty = np.empty((0, 4))
    assert run_probes("tilt", "box", empty, [], cfg, backend="reference") == []
    with pytest.raises(ValueError):
        run_probes("tilt", "box", np.zeros((2, 4)), [1], cfg)
    with pytest.raises(IndexError):
        run_tasks("lift_place", "box", np.zeros((1, 4)), [-1], [1], cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_cuda_repeated_mixed_bottle_pushes():
    """Exercise graph teardown and scratch reuse across mixed sweep durations."""
    cfg = load_config()
    rng = np.random.default_rng(56021)
    theta = rng.uniform([.05, .2, -.03, -.015], [.45, 1., .03, .015], (32, 4))
    actions = np.repeat([0, 25, 16], len(theta))
    seeds = rng.bit_generator.random_raw(len(actions))
    for _ in range(2):
        batch = run_tasks("push_to_target", "bottle", np.tile(theta, (3, 1)), actions, seeds, cfg)
        assert [r.action_index for r in batch] == actions.tolist()
        assert all(np.isfinite([r.margin, *r.info.values()]).all() for r in batch)
        # The slower, shortest sweep falls short. Preset 25 is viable on a
        # substantial part of this fixed prior sample.
        assert sum(r.success for r in batch[32:64]) > sum(r.success for r in batch[:32]) + 4
