"""Small checks for replay-based and log-based diagnosis."""
import json

import numpy as np

from probing.belief.particle import ParticleBelief
from probing.library.synthetic import generate
from probing.types import PROBES, SEQ_CHANNELS, SEQ_LEN, ProbeResult
from scripts.diagnose_alternatives import StudentParticle
from scripts.diagnose_gap import summarize
from probing.belief.robust import sequence_bank


def test_probe_counts_and_repeat_rate(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"args": {"belief": "gru"}}))
    row = dict(task="carry_tilt", episode=0, shape="box", selector="info_gain", penalty=.1,
               success=True, total_cost=3., probes=["tilt", "tilt"])
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    summary = summarize([tmp_path], "carry_tilt", 1)
    assert set(summary["shape"]) == {"ALL", "box"}
    assert summary["repeat"].eq(1).all() and summary["tilt"].eq(2).all()
    assert summary["full"].eq(0).all()


def test_training_replay_imputes_only_within_shape(tmp_path):
    lib = generate(4, np.random.default_rng(9))
    lib.shape[:] = ["box", "box", "bottle", "bottle"]
    ids = np.tile(np.arange(len(PROBES)), (2, 1))
    seq = np.broadcast_to(np.arange(8).reshape(2, 4, 1, 1), (*ids.shape, SEQ_LEN, SEQ_CHANNELS))
    path = tmp_path / "recordings.npz"
    np.savez(path, theta=lib.theta[[0, 2]], probes=ids, seq=seq)
    replay = sequence_bank(lib, path)
    np.testing.assert_array_equal(replay[:, :, 0, 0], seq[[0, 0, 1, 1], :, 0, 0])


def test_student_t_ablation_retains_mass_for_extreme_outlier():
    lib = generate(20, np.random.default_rng(8))
    p = "tilt"
    huge = ProbeResult(p, lib.feat[p][0] + 1e6, np.empty(0), 1.5)
    student, baseline = StudentParticle(lib), ParticleBelief(lib)
    for belief in (student, baseline):
        belief.update(p, huge)
    assert student.ess() > baseline.ess()
