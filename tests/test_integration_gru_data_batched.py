import numpy as np

from probing.library.synthetic import generate
from probing.types import SEQ_CHANNELS, SEQ_LEN, load_config
from scripts.gen_gru_data import generate_batched


def test_batched_histories_fill_only_probed_steps():
    lib = generate(4, np.random.default_rng(3))
    data = generate_batched(lib, load_config("nominal"), 4, seed=11, backend="reference")
    assert data["seq"].shape == (4, 4, SEQ_LEN, SEQ_CHANNELS)
    probed = data["probes"] >= 0
    # Trailing -1 padding and sequences exactly where a probe ran.
    assert all((row[row >= 0].size == np.argmin(np.r_[row >= 0, False])) for row in data["probes"])
    assert np.isfinite(data["seq"]).all()
    assert (np.abs(data["seq"][~probed]).sum() == 0)
    assert (np.abs(data["seq"][probed]).reshape(probed.sum(), -1).sum(1) > 0).all()
