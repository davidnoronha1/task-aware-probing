"""Bayes updates on fixed library support with diagonal Gaussian observation noise."""
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp, xlogy
from scipy.stats import chi2

from probing.library.store import Library
from probing.types import ProbeResult, THETA_NAMES, load_config


@lru_cache(maxsize=1)
def _nominal_bounds() -> np.ndarray:
    prior = load_config()["prior"]
    return np.array([prior[k] for k in THETA_NAMES])


def grid_ids(theta: np.ndarray, bins: int = 6) -> np.ndarray:
    """Occupied cells of a fixed nominal-prior grid. Overflow clips to edge cells."""
    lo, hi = _nominal_bounds().T
    cells = np.clip(np.floor(bins * (theta - lo) / (hi - lo)), 0, bins - 1).astype(int)
    flat = np.ravel_multi_index(cells.T, (bins,) * len(lo))
    return np.unique(flat, return_inverse=True)[1]


def grid_entropy(weights: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of cell masses, vectorised over leading axes."""
    rows = weights.reshape(-1, weights.shape[-1])
    n_cells = int(ids.max()) + 1
    offsets = n_cells * np.arange(len(rows))[:, None]
    mass = np.bincount((ids + offsets).ravel(), rows.ravel(),
                       minlength=len(rows) * n_cells).reshape(len(rows), n_cells)
    return -xlogy(mass, mass).sum(axis=-1).reshape(weights.shape[:-1])


def log_posterior(log_prior: np.ndarray, observations: np.ndarray, feat: np.ndarray,
                  sigma: np.ndarray) -> np.ndarray:
    """Evaluate batches of log posteriors, using a numerical floor for noiseless channels."""
    residual = (observations[..., None, :] - feat) / np.maximum(sigma, 1e-12)
    score = log_prior - .5 * np.einsum("...f,...f->...", residual, residual)
    # Shift before normalisation to retain precision even at vanishing noise.
    score -= score.max(axis=-1, keepdims=True)
    return score - logsumexp(score, axis=-1, keepdims=True)


@lru_cache(maxsize=None)
def _radius_squared(dim: int, alpha: float) -> float:
    return float(chi2.isf(alpha / 2, dim))


def predictive_scale(weights: np.ndarray, features: np.ndarray, sigma: np.ndarray,
                     observation: np.ndarray, alpha: float = .001) -> float:
    """Scale needed for a retained noise ellipsoid to reach the observation.

    Each omitted component has mass below alpha/(2N), so their total mass
    is at most alpha/2. Conditional on a retained component, its ellipsoid
    misses at most alpha/2 under the nominal Gaussian model.
    """
    if not np.all(np.isfinite(observation)):
        return np.inf
    delta = (observation - features) / np.maximum(sigma, 1e-12)
    squared = np.einsum("ij,ij->i", delta, delta)
    retained = weights >= alpha / (2 * len(weights))
    nearest = np.min(squared, where=retained, initial=np.inf)
    return float(np.sqrt(nearest / _radius_squared(len(sigma), alpha)))


class ParticleBelief:
    """Fixed-support filter with optional predictive screening before assimilation."""
    def __init__(self, lib: Library, weights: np.ndarray | None = None, *, robust: bool = False):
        self.robust = robust
        self.rejected = 0
        self.lib = lib
        w = np.ones(len(lib.theta)) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (len(lib.theta),) or np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() == 0:
            raise ValueError("Invalid prior weights")
        self.weights = w / w.sum()
        with np.errstate(divide="ignore"):
            self._log_weights = np.log(self.weights)
        self._cells = grid_ids(lib.theta)

    def copy(self) -> "ParticleBelief":
        from copy import copy
        result = copy(self)
        result.weights = self.weights.copy()
        result._log_weights = self._log_weights.copy()
        return result

    def update(self, probe: str, result: ProbeResult) -> None:
        if self.robust and predictive_scale(self.weights, self.lib.feat[probe],
                                            self.lib.sigma[probe], result.features) > 1:
            self.rejected += 1
            return
        self._log_weights = log_posterior(self._log_weights, result.features,
                                          self.lib.feat[probe], self.lib.sigma[probe])
        self.weights = np.exp(self._log_weights)

    def mean(self) -> np.ndarray:
        return self.weights @ self.lib.theta

    def entropy(self) -> float:
        return float(grid_entropy(self.weights, self._cells))

    def ess(self) -> float:
        return float(1 / (self.weights @ self.weights))

    def posterior_samples(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.lib.theta[rng.choice(len(self.weights), n, p=self.weights)]
