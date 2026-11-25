"""Decision layer checks on explicit, simulator-independent tables."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from probing.belief.particle import ParticleBelief
from probing.episode import run
from probing.library.build import build
from probing.library.store import Library
from probing.library.synthetic import generate
from probing.planner import oracle, plan
from probing.selection import Selector
from probing.types import ACT, PROBES, TASKS, ProbeResult, Theta, load_config


@pytest.fixture
def rng():
    return np.random.default_rng(360)


def test_schema_roundtrip_and_action_gap(tmp_path, rng):
    lib = generate(2000, rng)
    path = tmp_path / "library.npz"
    lib.save(path)
    other = Library.load(path)
    assert other.meta == lib.meta
    assert other.shape.dtype == np.dtype("U16")
    mask = np.arange(len(lib.theta)) % 2 == 0
    half = other.subset(mask)
    for p in PROBES:
        np.testing.assert_equal(half.feat[p], lib.feat[p][mask])
        np.testing.assert_equal(other.sigma[p], lib.sigma[p])
    for t in TASKS:
        values = other.success[t]
        assert values.dtype == np.float32
        assert values.max(1).mean() - values.mean(0).max() >= .25
        for i in [0, 3, 38]:
            index, score = oracle(i, t, other)
            assert score == values[i].max() == values[i, index]


def test_posterior_concentrates_and_copy_is_independent(rng):
    lib = generate(80, rng)
    b = ParticleBelief(lib)
    child = b.copy()
    lib.sigma["small_lift"][:] = 1e-9
    child.update("small_lift", ProbeResult("small_lift", lib.feat["small_lift"][7], np.empty(0), 1))
    np.testing.assert_allclose(child.mean(), lib.theta[7])
    assert child.weights[7] > .9999 and child.ess() == pytest.approx(1)
    assert child.entropy() == pytest.approx(0)
    assert b.ess() == pytest.approx(80) and b.entropy() > 0
    assert plan(child, TASKS[0], lib) == oracle(7, TASKS[0], lib)
    pair = lib.subset([0, 0])
    assert ParticleBelief(pair).entropy() == pytest.approx(0)


def bits_library(rng):
    lib = generate(4, rng)
    for p in PROBES:
        lib.feat[p] = np.zeros((4, 1))
        lib.sigma[p] = np.array([.01])
    a, b = np.indices((2, 2)).reshape(2, 4)
    lib.feat["small_lift"][:, 0] = a
    lib.feat["tilt"][:, 0] = b
    for task, targets in zip(TASKS, (a, a ^ b, b)):
        lib.actions[task] = np.arange(2)[:, None]
        lib.success[task] = np.eye(2)[targets]
    return lib


def test_value_of_information_and_selective_probes(rng):
    lib = bits_library(rng)
    belief = ParticleBelief(lib)
    selector = Selector("task_aware", penalty=.05)
    for task, probe in [("lift_place", "small_lift"), ("carry_tilt", "tilt")]:
        gains = selector.scores(belief, task, lib, 0, 0, rng)
        assert gains[probe] == pytest.approx(.5)
        assert min(gains.values()) >= -1e-8
        assert gains["centre_push"] == pytest.approx(0)
        assert selector.choose(belief, task, lib, 0, 0, rng) == probe
    info = Selector("info_gain").scores(belief, "lift_place", lib, 0, 0, rng)
    assert info["centre_push"] == pytest.approx(0)
    assert info["tilt"] > .5


def test_two_step_complementarity_and_budget(rng):
    lib = bits_library(rng)
    belief = ParticleBelief(lib)
    args = (belief, "push_to_target", lib)
    assert Selector("task_aware").choose(*args, 0, 0, rng) == ACT
    two = Selector("task_aware2")
    assert two.choose(*args, 0, 0, rng) in ("tilt", "small_lift")
    assert two.choose(*args, 0, 3, rng) == ACT
    assert two.choose(*args, 3.5, 0, rng) == ACT


def test_episode_reads_observations_from_truth_and_logs_costs(rng):
    lib = generate(90, rng)
    truth = lib.subset([89])
    support = lib.subset(np.arange(89))
    seen = []
    selector = Selector("fixed")

    def observe(probe, theta, noise_rng):
        seen.append((probe, theta, noise_rng))
        return ProbeResult(probe, truth.feat[probe][0], np.empty(0), selector.cost[probe])

    result = run(selector, TASKS[0], support, truth, 0, rng, observe)
    json.dumps(result)
    assert result["probes"] == list(PROBES) and result["total_cost"] == 3.5
    assert len(result["entropy"]) == len(result["decision_seconds"]) == len(PROBES) + 1
    assert all(t == Theta.from_vec(truth.theta[0]) for _, t, _ in seen)
    assert result["true_success_probability"] == truth.success[TASKS[0]][0, result["action"]]
    assert run(Selector("oracle"), TASKS[0], support, truth, 0, rng)["expected_success"] == oracle(0, TASKS[0], truth)[1]


def test_sim_builder_reproducible_and_pools_within_object_variance(rng, monkeypatch):
    def probe(p, obj, rng, cfg, noise):
        return SimpleNamespace(features=np.array([obj.mass + (rng.normal(0, .01) if noise else 0)]))

    def task(t, i, obj, rng, cfg):
        return SimpleNamespace(success=(i == (obj.mass > .2)))

    monkeypatch.setitem(sys.modules, "probing.sim.probes", SimpleNamespace(run_probe=probe))
    monkeypatch.setitem(sys.modules, "probing.sim.tasks",
                        SimpleNamespace(run_task=task, action_table=lambda t, cfg: np.arange(2)[:, None]))
    objects = [Theta.from_vec(v) for v in generate(8, rng).theta]
    args = (objects, load_config())
    serial, parallel = [build(*args, np.random.default_rng(93), workers=n,
                              n_noise_repeats=100) for n in [1, 2]]
    for p in PROBES:
        np.testing.assert_allclose(serial.feat[p][:, 0], serial.theta[:, 0], atol=.004)
        np.testing.assert_equal(serial.sigma[p], parallel.sigma[p])
        assert serial.sigma[p][0] == pytest.approx(.01, abs=.002)
    assert np.all(serial.success[TASKS[0]].sum(axis=1) == 1)


def test_ladder_outputs(tmp_path):
    import csv
    import subprocess
    from probing.types import ROOT

    subprocess.run([sys.executable, str(ROOT / "scripts/run_ladder_synthetic.py"),
                    "--support", "16", "--episodes", "2", "--seeds", "1",
                    "--penalties", ".1", "--info-penalties", "1", "--m", "2",
                    "--inner-m", "2", "--output", str(tmp_path)], check=True)
    with (tmp_path / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7 * len(TASKS)
    for f in ["probe_choices.png", "success_cost.png"]:
        assert (tmp_path / f).read_bytes().startswith(b"\x89PNG")


def test_robust_pf_rejects_implausible_observations_and_recovers(rng):
    lib = bits_library(rng)
    belief = ParticleBelief(lib, robust=True)
    prior = belief.weights.copy()
    bad = ProbeResult("small_lift", np.array([50.]), np.empty(0), 1)
    normal = ProbeResult("tilt", np.array([1.]), np.empty(0), 1)
    standard = ParticleBelief(lib)
    standard.update("small_lift", bad)
    child = belief.copy()
    child.update("small_lift", bad)
    assert child.rejected == 1 and belief.rejected == 0
    np.testing.assert_array_equal(child.weights, prior)
    assert not np.allclose(standard.weights, prior)
    child.update("tilt", normal)
    reference = ParticleBelief(lib)
    reference.update("tilt", normal)
    np.testing.assert_array_equal(child.weights, reference.weights)


def test_predictive_check_uses_current_mass_and_zero_noise(rng):
    lib = bits_library(rng)
    lib.sigma["small_lift"][:] = 0
    result = ProbeResult("small_lift", np.ones(1), np.empty(0), 1)
    belief = ParticleBelief(lib, [.5, .5, 0, 0], robust=True)
    belief.update("small_lift", result)
    assert belief.rejected == 1
    broad = ParticleBelief(lib, robust=True)
    broad.update("small_lift", result)
    assert broad.rejected == 0
    broad.update("small_lift", ProbeResult("small_lift", np.array([np.nan]), np.empty(0), 1))
    assert broad.rejected == 1
    np.testing.assert_allclose(broad.weights, [0, 0, .5, .5])


@pytest.mark.parametrize("method", ["task_aware", "task_aware2", "info_gain"])
def test_distinct_selector_respects_history_and_exhaustion(method, rng):
    lib = bits_library(rng)
    belief = SimpleNamespace(weights=np.full(4, .25), history=[SimpleNamespace(probe="tilt")])
    selector = Selector(method, penalty=0, distinct_probes=True)
    assert "tilt" not in selector.scores(belief, "carry_tilt", lib, 1.5, 1, rng)
    belief.history = [SimpleNamespace(probe=p) for p in PROBES]
    selector.max_probes = 5
    assert selector.choose(belief, "carry_tilt", lib, 3.5, 4, rng) == ACT
