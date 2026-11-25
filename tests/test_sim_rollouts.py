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
