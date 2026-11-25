"""Exercise public CLIs, recorded GRU histories and both execution paths."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from probing.belief.gru_ensemble import GRUEnsemble
from probing.belief.seq_synthetic import HistoryDataset
from probing.library.store import Library
from probing.types import PROBES, ROOT, SEQ_CHANNELS, SEQ_LEN, TASKS, ProbeResult, load_config
from scripts.build_library import SPLIT_SEEDS, sample_objects


def cli(name: str, *args: object) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)], check=True)


@pytest.fixture(scope="module")
def library_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sim") / "train.npz"
    cli("build_library.py", "--shapes", "box", "--n", 6, "--workers", 2, "--split", "train",
        "--n-noise-repeats", 2, "--task-repeats", 1, "--out", path)
    lib = Library.load(path)
    assert len(lib.theta) == 6 and lib.meta["seed"] == SPLIT_SEEDS["train"]
    assert all(lib.success[t].shape == (6, len(lib.actions[t])) for t in TASKS)
    return path


def test_heldout_prior() -> None:
    cfg = load_config()
    objects = sample_objects(cfg, "heldout", None, 64, 1.5, np.random.default_rng(7))
    assert {obj.shape for obj in objects} == set(cfg["heldout_shapes"])
    assert max(obj.mass for obj in objects) > cfg["prior"]["mass"][1]
    assert len(set(SPLIT_SEEDS.values())) == len(SPLIT_SEEDS)


def test_gru_histories(library_path: Path, tmp_path: Path) -> None:
    path = tmp_path / "histories.npz"
    cli("gen_gru_data.py", "--library", library_path, "--workers", 2, "--n", 24, "--out", path)
    data = HistoryDataset.load(path)
    assert set((data.probes >= 0).sum(1)) == set(range(5))
    assert np.any(data.seq[data.probes >= 0]) and np.all(data.seq[data.probes < 0] == 0)
    assert set(map(tuple, data.theta)) <= set(map(tuple, Library.load(library_path).theta))


@pytest.mark.parametrize(("belief", "execute"), [("pf", "sim"), ("gru", "library")])
def test_ladder(library_path: Path, tmp_path: Path, belief: str, execute: str) -> None:
    lib = Library.load(library_path)
    support, truth = tmp_path / "support.npz", tmp_path / "truth.npz"
    lib.subset(np.arange(4)).save(support)
    lib.subset(np.arange(4, 6)).save(truth)
    checkpoint = tmp_path / "ensemble.pt"
    if belief == "gru":
        GRUEnsemble(n_members=1, hidden=8, device="cpu").save(checkpoint)
    cli("run_ladder.py", "--belief-lib", support, "--truth-lib", truth, "--belief", belief,
        "--checkpoint", checkpoint, "--observe", "sim", "--execute", execute, "--output", tmp_path,
        "--selectors", "none", "fixed", "--episodes", 1)
    records = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert len(records) == 2 * len(TASKS)
    for task in TASKS:
        none, fixed = [r for r in records if r["task"] == task]
        assert none["theta"] == fixed["theta"] and fixed["probes"] == list(PROBES)
        assert len(fixed["entropy"]) == len(PROBES) + 1
        assert isinstance(fixed["success"], bool)
        if execute == "sim":
            assert fixed["true_success_probability"] is None
            assert fixed["success"] == (fixed["margin"] > 0)
    assert len(pd.read_csv(tmp_path / "summary.csv")) == len(records)
    if belief == "pf":
        cli("report_ladder.py", "--dir", tmp_path)
        for name in ("success_cost.png", "probe_choices.png", "per_shape.png", "per_shape.csv"):
            assert (tmp_path / name).stat().st_size > 0


def test_canonical_gru_agrees_across_acquisition_orders(library_path: Path) -> None:
    from probing.belief.gru_ensemble import GRUBelief
    from probing.belief.robust import CanonicalGRUBelief

    lib = Library.load(library_path)
    model = GRUEnsemble(n_members=1, hidden=8, device="cpu")
    canonical = CanonicalGRUBelief(lib, model)
    reference = GRUBelief(lib, model)
    rng = np.random.default_rng(2601)
    readings = [ProbeResult(p, lib.feat[p][0], rng.normal(size=(SEQ_LEN, SEQ_CHANNELS)), 1.)
                for p in PROBES]
    for forward, reverse in zip(readings, reversed(readings)):
        reference.update(forward.probe, forward)
        canonical.update(reverse.probe, reverse)
    np.testing.assert_array_equal(canonical.weights, reference.weights)
    assert [r.probe for r in canonical.history] == list(PROBES)
    with pytest.raises(ValueError):
        canonical.update(PROBES[-1], readings[0])
    np.testing.assert_array_equal(canonical.weights, reference.weights)


def test_gru_replay_uses_checkpoint_posterior(library_path: Path, tmp_path: Path) -> None:
    from probing.belief.gru_ensemble import GRUBelief
    from probing.belief.robust import ReplayGRUBelief

    lib = Library.load(library_path)
    ensemble = GRUEnsemble(n_members=2, hidden=8, device="cpu")
    rng = np.random.default_rng(211)
    sequences = rng.normal(size=(len(lib.theta), 4, SEQ_LEN, SEQ_CHANNELS)).astype(np.float32)
    belief = ReplayGRUBelief(lib, ensemble, sequences)
    first = ProbeResult(PROBES[0], lib.feat[PROBES[0]][0], sequences[0, 0], 1)
    belief.update(first.probe, first)
    draws = np.random.default_rng(7).choice(len(lib.theta), size=5, p=belief.weights)
    batch = belief.predict_probe(PROBES[3], 5, np.random.default_rng(7))
    for posterior, i in zip(batch, draws):
        child = GRUBelief(lib, ensemble)
        child.update(first.probe, first)
        child.update(PROBES[3], ProbeResult(PROBES[3], lib.feat[PROBES[3]][i], sequences[i, 3], 1.5))
        np.testing.assert_allclose(posterior, child.weights, rtol=1e-5, atol=1e-8)
    assert belief.history == [first]
    archive, checkpoint = tmp_path / "train_history.npz", tmp_path / "checkpoint.pt"
    np.savez(archive, theta=lib.theta, probes=np.tile(np.arange(4), (len(lib.theta), 1)), seq=sequences)
    ensemble.save(checkpoint)
    cli("run_ladder.py", "--belief-lib", library_path, "--truth-lib", library_path, "--belief", "gru",
        "--checkpoint", checkpoint, "--robust", "--gru-histories", archive, "--selectors", "task_aware",
        "--penalties", .01, "--episodes", 1, "--output", tmp_path)
    assert len(pd.read_csv(tmp_path / "summary.csv")) == len(TASKS)
