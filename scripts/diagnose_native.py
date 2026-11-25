"""Ablate GRU-native one-step lookahead with nominal training-history replay."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from probing.belief.gru_ensemble import GRUEnsemble
from probing.belief.robust import ReplayGRUBelief, sequence_bank
from probing.library.store import Library
from probing.selection import Selector
from probing.sim_observe import run_sim_episode
from probing.types import TASKS, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("train", "truth", "histories", "checkpoint", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--objects", default=50, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, truth = Library.load(args.train), Library.load(args.truth)
    if not 1 <= args.objects <= len(truth.theta):
        parser.error("Invalid object count")
    ensemble = GRUEnsemble.load(args.checkpoint, device="cpu")
    bank = sequence_bank(train, args.histories)
    setup = {}
    for shape in np.unique(train.shape):
        mask = train.shape == shape
        lib = train.subset(mask)
        readings = bank[mask]
        selectors = [Selector(name, penalty=penalty, m=12)
                     for name, penalty in (("task_aware", .01), ("info_gain", .1))]
        setup[shape] = lib, ReplayGRUBelief(lib, ensemble, readings), selectors
    order = np.random.default_rng([802, 0]).permutation(len(truth.theta))[:args.objects]
    with args.output.open("w") as log:
        for world in ("nominal", "reality_gap_030"):
            cfg = load_config(world)
            for episode, index in enumerate(order):
                lib, prior, selectors = setup[truth.shape[index]]
                for selector in selectors:
                    rng = np.random.default_rng([801, 0, episode, TASKS.index("carry_tilt")])
                    rec = run_sim_episode(selector, "carry_tilt", lib, truth, index, rng, cfg, belief=prior)
                    print(json.dumps(rec | dict(world=world, episode=episode)), file=log)


if __name__ == "__main__":
    main()
