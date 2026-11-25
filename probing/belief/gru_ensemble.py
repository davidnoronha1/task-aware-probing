"""Bootstrapped recurrent Gaussian posteriors from raw probe histories."""
from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from scipy.special import logsumexp
from torch import Tensor, nn
from torch.nn import functional as F

from probing.belief.particle import grid_entropy, grid_ids
from probing.belief.seq_synthetic import HistoryDataset, prior_bounds
from probing.types import PROBES, SEQ_CHANNELS, SEQ_LEN, ProbeResult


class Support(Protocol):
    theta: np.ndarray


class _Member(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8 * SEQ_CHANNELS, hidden), nn.SiLU())
        self.gru = nn.GRU(hidden + len(PROBES), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 8))

    def forward(self, raw: Tensor, probes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        prior = raw.new_zeros((len(raw), 1, self.gru.hidden_size))
        states = prior
        if probes.shape[1]:
            identity = F.one_hot(probes.clamp_min(0), len(PROBES))
            encoded = torch.cat((self.encoder(raw), identity), dim=-1)
            states = torch.cat((prior, self.gru(encoded)[0]), dim=1)
        mean, log_std = self.head(states).chunk(2, dim=-1)
        return mean, log_std.clamp(-5, 2), states


def mixture_logpdf(theta: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Joint log density in physical units. Axis zero indexes ensemble members."""
    z = (theta - means) / stds
    scores = -.5 * (z**2 + np.log(2 * np.pi)).sum(axis=-1) - np.log(stds).sum(axis=-1)
    return logsumexp(scores, axis=0) - np.log(len(means))


class GRUEnsemble(nn.Module):
    """Fit Gaussian heads in nominal-prior units and predict in physical units."""

    def __init__(self, n_members: int = 5, hidden: int = 48, seed: int = 42,
                 device: str | None = None):
        super().__init__()
        if n_members < 1:
            raise ValueError("At least one ensemble member is required")
        self.seed, self.hidden = seed, hidden
        self.members = nn.ModuleList()
        with torch.random.fork_rng(devices=[]):
            for i in range(n_members):
                torch.random.default_generator.manual_seed(seed + i)
                self.members.append(_Member(hidden))
        lo, hi = prior_bounds().T
        self.register_buffer("center", torch.tensor((lo + hi) / 2, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor((hi - lo) / np.sqrt(12), dtype=torch.float32))
        self.register_buffer("sensor_scale", torch.ones(SEQ_CHANNELS))
        self.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def _inputs(self, seq: np.ndarray, probes: np.ndarray) -> tuple[Tensor, Tensor]:
        # Average adjacent time samples; retain every channel and temporal bin.
        pooled = seq.reshape(*probes.shape, 8, SEQ_LEN // 8, SEQ_CHANNELS).mean(axis=-2)
        pooled = np.where(probes[:, :, None, None] >= 0, pooled, 0)
        device = self.center.device
        raw = torch.as_tensor(pooled, device=device, dtype=torch.float32)
        ids = torch.as_tensor(probes, device=device, dtype=torch.long)
        return raw, ids

    def fit(self, data: HistoryDataset, epochs: int = 30, batch_size: int = 96) -> None:
        """Bootstrap whole histories per member and supervise each observed prefix."""
        if min(len(data.theta), epochs, batch_size) < 1:
            raise ValueError("Training requires data, positive epochs and batch size")
        raw, ids = self._inputs(data.seq, data.probes)
        active = raw[ids >= 0]
        if active.numel():
            self.sensor_scale.copy_(active.square().mean((0, 1)).sqrt().clamp_min(.002))
        inputs = (raw / self.sensor_scale).flatten(2)
        target = torch.as_tensor(data.theta, device=raw.device, dtype=raw.dtype)
        target = (target - self.center) / self.scale
        mask = F.pad(ids >= 0, (1, 0), value=True)
        self.train()
        for i, member in enumerate(self.members):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, i]))
            bootstrap = rng.integers(len(target), size=len(target))
            optimizer = torch.optim.AdamW(member.parameters(), lr=.002)
            for _ in range(epochs):
                rng.shuffle(bootstrap)
                for start in range(0, len(bootstrap), batch_size):
                    rows = torch.as_tensor(bootstrap[start:start + batch_size], device=raw.device)
                    mu, log_std, _ = member(inputs[rows], ids[rows])
                    residual = (target[rows, None] - mu) * torch.exp(-log_std)
                    nll = (.5 * residual.square() + log_std).sum(-1)
                    loss = nll[mask[rows]].mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(member.parameters(), 5.)
                    optimizer.step()
        self.eval()

    @torch.inference_mode()
    def prefix_predictions(self, seq: np.ndarray, probes: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Member means, stds and hidden states (member,row,prefix,coordinate).

        Only prefixes up to each row's observed history length are meaningful.
        """
        raw, ids = self._inputs(seq, probes)
        inputs = (raw / self.sensor_scale).flatten(2)
        outputs = []
        for member in self.members:
            mean, log_std, state = member(inputs, ids)
            outputs.append((mean * self.scale + self.center, log_std.exp() * self.scale, state))
        return tuple(torch.stack(group).cpu().numpy() for group in zip(*outputs))

    def _history_outputs(self, history: list[ProbeResult]) -> tuple[np.ndarray, ...]:
        ids = np.array([[PROBES.index(r.probe) for r in history]], dtype=np.int64)
        seq = np.array([r.seq for r in history], dtype=np.float32)
        if history and seq.shape != (len(history), SEQ_LEN, SEQ_CHANNELS):
            raise ValueError("Unexpected raw sequence shape")
        return self.prefix_predictions(seq.reshape(1, len(history), SEQ_LEN, SEQ_CHANNELS), ids)

    def member_predictions(self, history: list[ProbeResult]) -> tuple[np.ndarray, np.ndarray]:
        """Return physical means and standard deviations (members,4)."""
        means, stds, _ = self._history_outputs(history)
        return means[:, 0, -1], stds[:, 0, -1]

    def predict(self, history: list[ProbeResult]) -> tuple[np.ndarray, np.ndarray]:
        means, stds = self.member_predictions(history)
        return means.mean(0), np.sqrt(np.mean(stds**2, axis=0) + means.var(0))

    def hidden_states(self, history: list[ProbeResult]) -> np.ndarray:
        """Return frozen states (members, prefixes including empty, hidden size)."""
        return self._history_outputs(history)[2][:, 0]

    def save(self, path: Path) -> None:
        torch.save(dict(state=self.state_dict(), n_members=len(self.members),
                        hidden=self.hidden, seed=self.seed), path)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> GRUEnsemble:
        record = torch.load(path, map_location="cpu", weights_only=True)
        state = record.pop("state")
        model = cls(**record, device=device)
        model.load_state_dict(state)
        return model.eval()


class GRUBelief:
    """Project the posterior for the entire history onto fixed library support."""

    def __init__(self, lib: Support, ensemble: GRUEnsemble):
        self.lib, self.ensemble = lib, ensemble
        if not len(lib.theta):
            raise ValueError("Empty library support")
        self.history: list[ProbeResult] = []
        self.weights = np.full(len(lib.theta), 1 / len(lib.theta))
        self._cells = grid_ids(lib.theta)

    def update(self, probe: str, result: ProbeResult) -> None:
        if probe != result.probe:
            raise ValueError("Probe identity mismatch")
        history = self.history + [result]
        means, stds = self.ensemble.member_predictions(history)
        logw = mixture_logpdf(self.lib.theta, means[:, None], stds[:, None])
        self.weights = np.exp(logw - logsumexp(logw))
        self.history = history

    def copy(self) -> GRUBelief:
        other = copy(self)
        other.weights = self.weights.copy()
        other.history = self.history.copy()
        return other

    def mean(self) -> np.ndarray:
        return self.weights @ self.lib.theta

    def entropy(self) -> float:
        return float(grid_entropy(self.weights, self._cells))

    def ess(self) -> float:
        return float(1 / (self.weights @ self.weights))
