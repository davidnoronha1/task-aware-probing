"""Noisy SO-101-like joint histories for developing the learned belief offline."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from probing.types import PROBES, SEQ_LEN, SEQ_CHANNELS, THETA_NAMES, load_config


@lru_cache(maxsize=1)
def prior_bounds() -> np.ndarray:
    """Return nominal property bounds in the shared property order."""
    prior = load_config()["prior"]
    return np.array([prior[name] for name in THETA_NAMES])


_TIME = np.linspace(0, 1, SEQ_LEN)
_WINDOW = np.minimum(np.clip((_TIME - .1) * 5, 0, 1), np.clip((.9 - _TIME) * 5, 0, 1))
_SWING = np.sin(2 * np.pi * _TIME) * _WINDOW
_TICK = np.array([2 * np.pi / 4096] * 6 + [.0034] * 6)


def synthetic_probe_seq(probe: str, theta_vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate six joint angles followed by six load readings per sample."""
    mass, friction, x, y = theta_vec
    seq = np.zeros((SEQ_LEN, SEQ_CHANNELS))
    angle, load = seq[:, :6], seq[:, 6:]
    contact = _WINDOW * rng.normal(1, .025)
    if probe == "small_lift":
        angle[:, 1] = .22 * contact
        angle[:, 2] = -.32 * contact
        load[:, 1] = 2.2 * mass * contact
        load[:, 2] = -1.4 * mass * contact
        load[:, 3] = 9.81 * mass * x * contact
        load[:, 4] = 9.81 * mass * y * contact
    elif probe in ("centre_push", "offcentre_push"):
        resistance = mass * friction
        travel = .04 / (.08 + resistance)
        angle[:, 1] = travel * contact
        angle[:, 2] = -.55 * travel * contact
        load[:, 1] = 2.5 * resistance * contact
        if probe == "offcentre_push":
            angle[:, 0] = travel * (.18 - 9 * y) * contact
            load[:, 4] = 8 * mass * (.018 - y) * contact
    elif probe == "tilt":
        angle[:, 3] = .26 * _SWING
        load[:, 1] = 1.4 * mass * contact
        load[:, 3] = mass * (.45 * _SWING + 9.81 * x * contact)
        load[:, 4] = 9.81 * mass * y * _SWING
    else:
        raise ValueError(f"Unknown probe {probe!r}")
    # Sensor bias varies between approaches. Quantise after adding read noise.
    noise = np.array([.0015] * 6 + [.03] * 6)
    seq += rng.normal(size=SEQ_CHANNELS) * noise * .4
    seq += rng.normal(size=seq.shape) * noise
    return (np.rint(seq / _TICK) * _TICK).astype(np.float32)


@dataclass
class HistoryDataset:
    """NPZ arrays: theta (N,4), probes (N,T) integer IDs, seq (N,T,64,12).

    T is 0 through 4. Use trailing -1 probe IDs for padding shorter rows.
    """
    theta: np.ndarray
    probes: np.ndarray
    seq: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.theta)
        if self.theta.shape != (n, len(THETA_NAMES)) or not np.isfinite(self.theta).all():
            raise ValueError("Expected finite theta (N,4)")
        if self.probes.ndim != 2 or self.probes.shape[0] != n or self.probes.shape[1] > 4:
            raise ValueError("Expected probes (N,T) with T <= 4")
        if not np.issubdtype(self.probes.dtype, np.integer) or np.any(
            (self.probes < -1) | (self.probes >= len(PROBES))
        ) or np.any(np.diff((self.probes >= 0).astype(int), axis=1) > 0):
            raise ValueError("Expected integer probe IDs with trailing -1 padding")
        if self.seq.shape != (*self.probes.shape, SEQ_LEN, SEQ_CHANNELS):
            raise ValueError("Unexpected raw sequence shape")
        if not np.isfinite(self.seq[self.probes >= 0]).all():
            raise ValueError("Nonfinite sensor reading")

    @classmethod
    def load(cls, path: Path) -> "HistoryDataset":
        with np.load(path, allow_pickle=False) as data:
            return cls(*(data[key] for key in ("theta", "probes", "seq")))

    def subset(self, indices: np.ndarray) -> "HistoryDataset":
        return HistoryDataset(self.theta[indices], self.probes[indices], self.seq[indices])


def synthetic_histories(n: int, rng: np.random.Generator) -> HistoryDataset:
    """Sample independent objects and uniform random probe histories, with replacement."""
    theta = rng.uniform(*prior_bounds().T, size=(n, len(THETA_NAMES)))
    probes = rng.integers(len(PROBES), size=(n, 4))
    lengths = rng.integers(5, size=n)
    probes[np.arange(4) >= lengths[:, None]] = -1
    seq = np.zeros((n, 4, SEQ_LEN, SEQ_CHANNELS), np.float32)
    for row, step in zip(*np.where(probes >= 0)):
        seq[row, step] = synthetic_probe_seq(PROBES[probes[row, step]], theta[row], rng)
    return HistoryDataset(theta, probes, seq)
