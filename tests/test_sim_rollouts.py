import hashlib

import numpy as np
import pytest

from probing.sim.probes import feature_dim, run_probe
from probing.sim.tasks import action_table, run_task
from probing.types import PROBES, TASKS, SEQ_CHANNELS, SEQ_LEN, Theta, load_config


@pytest.mark.parametrize("probe", PROBES)
def test_seeded_probe(probe):
    cfg = load_config()
    theta = Theta(.22, .75, -.015, .005)
    def trial(seed, noise):
        return run_probe(probe, theta, np.random.default_rng(seed), cfg, noise)
    a, b = trial(6, True), trial(6, True)
    np.testing.assert_array_equal(a.features, b.features)
    np.testing.assert_array_equal(a.seq, b.seq)
    assert np.isfinite(a.seq).all() and a.seq.shape == (SEQ_LEN, SEQ_CHANNELS)
    assert np.isfinite(a.features).all() and a.features.shape == (feature_dim(probe),)
    assert a.cost == cfg["probes"][probe]["cost"]
    clean = trial(7, False)
    np.testing.assert_array_equal(clean.features, trial(8, False).features)
    assert not np.array_equal(a.seq, clean.seq)


@pytest.mark.parametrize("task", TASKS)
def test_action_grid_and_result(task):
    cfg = load_config()
    table = action_table(task, cfg)
    assert 20 <= len(table) == len(np.unique(table, axis=0)) <= 60
    r = run_task(task, len(table)//2, Theta(.3, .65, .018, 0.), np.random.default_rng(9), cfg)
    assert np.isfinite(r.margin) and r.success == (r.margin > 0)


@pytest.mark.parametrize("shape", ["box", "bottle", "tall_box", "wide_box"])
@pytest.mark.parametrize("task", TASKS)
def test_mid_prior_has_successful_action(shape, task):
    """The same noisy approach must admit a viable command on each shape."""
    cfg = load_config()
    theta = Theta(.25, .6, .015, -.005, shape)
    assert any(run_task(task, i, theta, np.random.default_rng(17), cfg).success
               for i in range(len(action_table(task, cfg))))


@pytest.mark.parametrize("weight_x, aligned, opposite", [(-.023, -.024, .016), (.023, .016, -.024)])
def test_carry_failure_is_rotation_in_the_grasp(weight_x, aligned, opposite):
    cfg = load_config()
    table = action_table("carry_tilt", cfg)
    theta = Theta(.3, .65, weight_x, 0.)
    rotations = []
    for offset in (aligned, opposite):
        index, = np.flatnonzero(np.all(np.isclose(table, [offset, -.55, 1.1]), axis=1))
        result = run_task("carry_tilt", int(index), theta, np.random.default_rng(2), cfg)
        rotations.append(result.info["slip_rot"])
    assert rotations[0] < cfg["tasks"]["carry_tilt"]["max_slip_rot"] < rotations[1]


def test_splayed_push_restores_grip_contact():
    """A task rollout must leave the cached bottle usable for a subsequent probe."""
    cfg = load_config()
    theta = Theta(.25, .6, .015, -.005, "bottle")
    before = run_probe("tilt", theta, np.random.default_rng(4), cfg)
    run_task("push_to_target", 35, theta, np.random.default_rng(8), cfg)
    after = run_probe("tilt", theta, np.random.default_rng(4), cfg)
    np.testing.assert_array_equal(before.seq, after.seq)


@pytest.mark.parametrize("task,digest", [
    ("lift_place", "0d1ccb3b305b512844ba1436ec0f39e8a36676eae4dc6aeffed5515c3c4c4d63"),
    ("push_to_target", "5f8926bbcf17f17b3c7700cae2a1ce46b5c18a80bcfe991ee2b29402d5344830"),
    ("carry_tilt", "30250a149330ba00332938284ecaee20bc0d4b12ee74160cc40aab2de7e534bc"),
])
def test_frozen_action_table(task, digest):
    """Library action indices refer to the exact float64 rows in commit 1a6b764."""
    table = action_table(task, load_config())
    assert table.shape == (54 if task == "carry_tilt" else 60, 3)
    assert hashlib.sha256(table.astype("<f8").tobytes()).hexdigest() == digest


@pytest.mark.parametrize("shape", ["bottle", "tall_box"])
def test_tilt_resolves_weight_offset_under_pose_noise(shape):
    """At fixed mass, adjacent CoM locations produce distinct wrist loads."""
    cfg = load_config()
    groups = []
    for offset in (-.020, 0., .020):
        theta = Theta(.34, .65, offset, 0., shape)
        trials = [run_probe("tilt", theta, np.random.default_rng(seed), cfg)
                  for seed in (4, 12, 341, 77)]
        assert min(r.info["held_height_m"] for r in trials) > .020
        groups.append([r.features[1] for r in trials])
    for left, right in zip(groups, groups[1:]):
        assert min(left) > max(right)
