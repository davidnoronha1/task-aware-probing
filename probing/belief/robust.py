"""GRU belief adapters for canonical ordering and training-sequence replay."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from probing.belief.gru_ensemble import GRUBelief, GRUEnsemble
from probing.belief.seq_synthetic import HistoryDataset
from probing.library.store import Library
from probing.types import PROBES, ProbeResult, SEQ_CHANNELS, SEQ_LEN


class CanonicalGRUBelief(GRUBelief):
    """Present independent probe readings to the recurrent encoder in fixed order."""

    def update(self, probe: str, result: ProbeResult) -> None:
        if probe != result.probe:
            raise ValueError("Probe identity mismatch")
        ordered = sorted([*self.history, result], key=lambda reading: PROBES.index(reading.probe))
        # The parent processes a whole history in one pass. Stage its prefix on
        # a copy so a failed inference cannot leave the live history half updated.
        staged = self.copy()
        staged.history = ordered[:-1]
        last = ordered[-1]
        GRUBelief.update(staged, last.probe, last)
        self.history, self.weights = staged.history, staged.weights


def sequence_bank(train: Library, histories: Path) -> np.ndarray:
    """Keep the first recorded sequence per training row and probe.

    Fill missing recordings from the nearest recorded row of the same visible
    shape, measuring theta distance in training standard deviations.
    """
    if train.meta.get("split", "train") != "train":
        raise ValueError("GRU replay requires training library support")
    data = HistoryDataset.load(histories)
    index = {tuple(v): i for i, v in enumerate(train.theta)}
    if len(index) != len(train.theta):
        raise ValueError("Cannot identify training rows from theta alone")
    try:
        rows = np.array([index[tuple(v)] for v in data.theta], dtype=int)
    except KeyError as exc:
        raise ValueError("Replay history theta is absent from the training library") from exc
    bank = np.empty((len(train.theta), len(PROBES), SEQ_LEN, SEQ_CHANNELS), dtype=np.float32)
    for p in range(len(PROBES)):
        h, t = np.where(data.probes == p)
        present, first = np.unique(rows[h], return_index=True)
        bank[present, p] = data.seq[h[first], t[first]]
        for shape in np.unique(train.shape):
            members = np.flatnonzero(train.shape == shape)
            known = np.intersect1d(members, present)
            missing = np.setdiff1d(members, known)
            if not len(known):
                raise ValueError(f"No training recordings for {shape} and {PROBES[p]}")
            scale = np.maximum(train.theta[members].std(0), 1e-12)
            _, nearest = cKDTree(train.theta[known] / scale).query(train.theta[missing] / scale)
            bank[missing, p] = bank[known[nearest], p]
    return bank


class ReplayGRUBelief(GRUBelief):
    """Use nominal training recordings to sample next-observation posteriors."""

    def __init__(self, lib: Library, ensemble: GRUEnsemble, sequences: np.ndarray):
        super().__init__(lib, ensemble)
        if sequences.shape != (len(lib.theta), len(PROBES), SEQ_LEN, SEQ_CHANNELS):
            raise ValueError("Replay sequences must align with the belief library")
        self.sequences = sequences
        self.center = lib.theta.mean(axis=0)
        centered = lib.theta - self.center
        self.basis = np.concatenate([centered, centered**2], axis=1).T.copy()

    def predict_probe(self, probe: str, m: int, rng: np.random.Generator) -> np.ndarray:
        """Draw training rows from the belief and append their raw readings to its history."""
        raw = np.empty((m, len(self.history) + 1, SEQ_LEN, SEQ_CHANNELS), dtype=np.float32)
        ids = np.empty(raw.shape[:2], dtype=int)
        for j, reading in enumerate(self.history):
            raw[:, j] = reading.seq
            ids[:, j] = PROBES.index(reading.probe)
        rows = rng.choice(len(self.weights), size=m, p=self.weights)
        probe_id = PROBES.index(probe)
        raw[:, -1] = self.sequences[rows, probe_id]
        ids[:, -1] = probe_id
        means, stds, _ = self.ensemble.prefix_predictions(raw, ids)
        # Expand the diagonal Gaussian quadratic once per ensemble member and
        # draw. A matrix product scores the library without an M x N x D residual.
        mu = means[:, :, -1].astype(float) - self.center
        sigma = stds[:, :, -1].astype(float)
        precision = sigma**-2
        coef = np.concatenate([mu * precision, -.5 * precision], axis=-1)
        offset = (-.5 * mu**2 * precision - np.log(sigma)).sum(axis=-1)
        logw = logsumexp(coef @ self.basis + offset[..., None], axis=0)
        return np.exp(logw - logsumexp(logw, axis=-1, keepdims=True))
