"""Ablate tempered GRU lookahead and a Student-t PF on matched carry episodes."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.special import logsumexp
import torch

from probing.belief.gru_ensemble import GRUBelief, GRUEnsemble
from probing.belief.particle import ParticleBelief, predictive_scale
from probing.library.store import Library
from probing.selection import Selector
from probing.sim_observe import run_sim_episode
from probing.types import ProbeResult, TASKS, load_config


class TemperedGRU(GRUBelief):
    """Estimate a common scale excess from observations before assimilating them."""
    inflation: float = 1.

    def update(self, probe: str, result: ProbeResult) -> None:
        scale = predictive_scale(self.weights, self.lib.feat[probe], self.lib.sigma[probe], result.features)
        self.inflation = max(self.inflation, scale)
        super().update(probe, result)


class TemperedLookahead(Selector):
    def scores(self, belief: TemperedGRU, task: str, lib: Library, spent_cost: float,
               n_probes: int, rng: np.random.Generator) -> dict[str, float]:
        model = copy(lib)
        model.sigma = {p: s * belief.inflation for p, s in lib.sigma.items()}
        return super().scores(belief, task, model, spent_cost, n_probes, rng)


class StudentParticle(ParticleBelief):
    """Multivariate Student-t kernel with four degrees of freedom and Gaussian core scale."""
    def update(self, probe: str, result: ProbeResult) -> None:
        residual = (self.lib.feat[probe] - result.features) / np.maximum(self.lib.sigma[probe], 1e-12)
        d2 = np.einsum("if,if->i", residual, residual)
        score = self._log_weights - .5 * (4 + residual.shape[1]) * np.log1p(d2 / 4)
        self._log_weights = score - logsumexp(score)
        self.weights = np.exp(self._log_weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--objects", default=100, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, truth = Library.load(args.train), Library.load(args.truth)
    ensemble = GRUEnsemble.load(args.checkpoint, device="cpu")
    support = {s: train.subset(train.shape == s) for s in np.unique(train.shape)}
    priors = {s: (TemperedGRU(lib, ensemble), StudentParticle(lib)) for s, lib in support.items()}
    if not 1 <= args.objects <= len(truth.theta):
        parser.error("Invalid object count")
    order = np.random.default_rng([802, 0]).permutation(len(truth.theta))[:args.objects]
    with args.output.open("w") as log:
        for world in ("nominal", "reality_gap_030"):
            cfg = load_config(world)
            for episode, index in enumerate(order):
                shape = truth.shape[index]
                for name, penalty in (("task_aware", .01), ("info_gain", .1)):
                    for model, policy, prior in zip(("tempered_gru", "student_pf"),
                                                     (TemperedLookahead, Selector), priors[shape]):
                        selector = policy(name, penalty=penalty, m=12)
                        rng = np.random.default_rng([801, 0, episode, TASKS.index("carry_tilt")])
                        rec = run_sim_episode(selector, "carry_tilt", support[shape], truth, index, rng,
                                              cfg, belief=prior)
                        print(json.dumps(rec | dict(world=world, model=model, episode=episode)), file=log)


if __name__ == "__main__":
    main()
