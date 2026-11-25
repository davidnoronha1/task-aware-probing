import numpy as np

from scripts.task_check import task_statistics


def test_fractional_task_probabilities():
    success = np.array([[1., 0.], [0., .5], [0., 0.], [.5, 1.]])
    row = task_statistics("box", "lift_place", success)
    assert row["oracle"] == .625
    assert row["best_fixed"] == .375
    assert row["gap"] == .25
    assert row["infeasible"] == .25
