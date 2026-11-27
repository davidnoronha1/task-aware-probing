import numpy as np

from probing.library.synthetic import generate
from scripts.merge_libraries import merge


def test_merge_stacks_rows_and_keeps_shapes():
    a, b = generate(5, np.random.default_rng(0)), generate(3, np.random.default_rng(1))
    if a.var is None:
        a.var = {p: np.ones_like(f) for p, f in a.feat.items()}
        b.var = {p: np.ones_like(f) for p, f in b.feat.items()}
    b.shape[:] = "wide_box"
    m = merge([a, b])
    assert len(m.theta) == len(a.theta) + len(b.theta)
    assert (m.shape[-len(b.theta):] == "wide_box").all()
    for t in m.success:
        np.testing.assert_array_equal(m.success[t][:len(a.theta)], a.success[t])
    sub = m.subset(m.shape == "wide_box")
    np.testing.assert_array_equal(sub.theta, b.theta)
