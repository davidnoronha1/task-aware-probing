"""Budget-constrained probe policies with batched posterior-predictive lookahead."""
import numpy as np

from probing.belief.particle import grid_entropy, grid_ids, log_posterior
from probing.library.store import Library
from probing.planner import WeightedBelief
from probing.types import ACT, PROBES, load_config

SELECTORS = ("none", "random", "fixed", "info_gain", "task_aware", "task_aware2", "oracle")


def _predict(weights: np.ndarray, feat: np.ndarray, sigma: np.ndarray, m: int,
             rng: np.random.Generator) -> np.ndarray:
    """For B prior rows return B x M x N posterior weights."""
    cdf = np.cumsum(weights, axis=-1)
    cdf[:, -1] = 1
    # Flatten batch CDFs into disjoint unit intervals for one binary search.
    offsets = 2 * np.arange(len(weights))[:, None]
    draws = rng.random((len(weights), m))
    indices = np.searchsorted((cdf + offsets).ravel(), draws + offsets, side="right") % feat.shape[0]
    y = feat[indices] + rng.normal(size=(*indices.shape, feat.shape[1])) * sigma
    with np.errstate(divide="ignore"):
        prior = np.log(weights[:, None, :])
    return np.exp(log_posterior(prior, y, feat, sigma))


class Selector:
    """Adaptive distinct-probe policies read the learned belief's observation history."""

    def __init__(self, name: str, cfg: dict | None = None, penalty: float = .08,
                 m: int = 16, inner_m: int = 6, *, distinct_probes: bool = False):
        if name not in SELECTORS or m < 1 or inner_m < 1 or penalty < 0:
            raise ValueError("Invalid selector or lookahead parameters")
        self.distinct_probes = distinct_probes
        self.name = name
        cfg = load_config() if cfg is None else cfg
        self.cost = {p: float(cfg["probes"][p]["cost"]) for p in PROBES}
        self.max_cost = cfg["budget"]["max_cost"]
        self.max_probes = cfg["budget"]["max_probes"]
        self.penalty, self.m, self.inner_m = penalty, m, inner_m

    def _available(self, spent: float, n: int) -> list[str]:
        return [p for p in PROBES if n < self.max_probes and spent + self.cost[p] <= self.max_cost + 1e-12]

    def scores(self, belief: WeightedBelief, task: str, lib: Library, spent_cost: float,
               n_probes: int, rng: np.random.Generator) -> dict[str, float]:
        """Return gross expected gains, including optimal net continuation for two steps."""
        info = self.name == "info_gain"
        cells = grid_ids(lib.theta) if info else None
        table = lib.success[task].astype(float, copy=False)

        def value(w: np.ndarray) -> np.ndarray:
            return -grid_entropy(w, cells) if info else (w @ table).max(axis=-1)

        base = value(belief.weights)
        gains = {}
        predict_probe = getattr(belief, "predict_probe", None)
        seen = {r.probe for r in belief.history} if self.distinct_probes else set()
        for p in self._available(spent_cost, n_probes):
            if p in seen:
                continue
            if predict_probe is not None and self.name in ("task_aware", "info_gain"):
                post = predict_probe(p, self.m, rng)
            else:
                post = _predict(belief.weights[None], lib.feat[p], lib.sigma[p], self.m, rng)[0]
            best = value(post)
            if self.name == "task_aware2":
                for q in self._available(spent_cost + self.cost[p], n_probes + 1):
                    if self.distinct_probes and (q == p or q in seen):
                        continue
                    end = _predict(post, lib.feat[q], lib.sigma[q], self.inner_m, rng)
                    continuation = value(end).mean(axis=-1) - self.penalty * self.cost[q]
                    best = np.maximum(best, continuation)
            gains[p] = float(best.mean() - base)
        return gains

    def choose(self, belief: WeightedBelief, task: str, lib: Library, spent_cost: float,
               n_probes: int, rng: np.random.Generator) -> str:
        probes = self._available(spent_cost, n_probes)
        if not probes or self.name in ("none", "oracle"):
            return ACT
        if self.name == "random":
            return str(rng.choice(probes))
        if self.name == "fixed":
            return PROBES[n_probes] if n_probes < len(PROBES) and PROBES[n_probes] in probes else ACT
        gains = self.scores(belief, task, lib, spent_cost, n_probes, rng)
        net = {p: g - self.penalty * self.cost[p] for p, g in gains.items()}
        if not net:
            return ACT
        p = max(net, key=net.get)
        return p if net[p] > 1e-12 else ACT
