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
from probing.types import PROBES, ROOT, TASKS, load_config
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
