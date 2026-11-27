"""Check the public ladder CLI, manifest, episode order and summary files."""
import json
import sys

import numpy as np

from probing.library.synthetic import generate
from probing.types import TASKS
from scripts import run_ladder_batched


def test_robust_pf_ladder(tmp_path, monkeypatch):
    lib = generate(4, np.random.default_rng(23))
    support, truth = tmp_path / "support.npz", tmp_path / "truth.npz"
    lib.save(support)
    lib.subset(np.array([1])).save(truth)
    monkeypatch.setattr(sys, "argv", ["run_ladder_batched", "--belief-lib", str(support),
                        "--truth-lib", str(truth), "--robust", "--selectors", "fixed", "none",
                        "--observe", "library", "--backend", "reference", "--out", str(tmp_path)])
    run_ladder_batched.main()
    manifest = json.loads((tmp_path / "run.json").read_text())
    assert manifest["episodes"] == 2 * len(TASKS)
    assert manifest["args"]["backend"] == "reference"
    records = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert [(r["task"], r["selector"]) for r in records] == [
        (task, selector) for task in TASKS for selector in ("fixed", "none")]
    assert all("rejected_observations" in r for r in records)
    for name in ("summary.csv", "per_shape.csv"):
        assert len((tmp_path / name).read_text().splitlines()) == 1 + len(records)
