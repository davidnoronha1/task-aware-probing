"""Portable, pickle-free fixed-support property tables."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np

from probing.types import PROBES, TASKS, THETA_NAMES


def metadata(cfg: dict, version: str | None, repeats: int) -> dict:
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    return dict(config_hash=digest, mujoco_version=version, n_noise_repeats=repeats,
                date=datetime.now(timezone.utc).isoformat())


@dataclass
class Library:
    theta: np.ndarray
    shape: np.ndarray
    feat: dict
    sigma: dict
    success: dict
    actions: dict
    meta: dict
    # Optional per-object within-object feature variance, var[probe] (N, F_p). When present,
    # subset() re-estimates sigma on the selected rows (e.g. per shape) instead of keeping
    # the sigma pooled over the whole library.
    var: dict | None = None

    def __post_init__(self) -> None:
        self.theta = np.asarray(self.theta, dtype=np.float64)
        self.shape = np.asarray(self.shape, dtype="U16")
        n = len(self.theta)
        if n == 0 or self.theta.shape != (n, len(THETA_NAMES)) or self.shape.shape != (n,):
            raise ValueError("Invalid library support dimensions")
        for p in PROBES:
            f = self.feat[p] = np.asarray(self.feat[p], dtype=np.float64)
            s = self.sigma[p] = np.asarray(self.sigma[p], dtype=np.float64)
            if f.ndim != 2 or f.shape != (n, s.size) or s.ndim != 1 or np.any(s < 0):
                raise ValueError(f"Invalid feature or sigma dimensions for {p}")
        for t in TASKS:
            a = self.actions[t] = np.asarray(self.actions[t], dtype=np.float64)
            v = self.success[t] = np.asarray(self.success[t], dtype=np.float32)
            if a.ndim != 2 or not len(a) or v.shape != (n, len(a)) or not np.all((0 <= v) & (v <= 1)):
                raise ValueError(f"Invalid action or success table for {t}")
        if self.var is not None:
            for p in PROBES:
                v = self.var[p] = np.asarray(self.var[p], dtype=np.float64)
                if v.shape != self.feat[p].shape:
                    raise ValueError(f"Invalid variance dimensions for {p}")

    def subset(self, mask: np.ndarray) -> "Library":
        """Select rows by boolean mask or integer indices, preserving action order.

        With per-object variances, sigma is re-pooled over the selected rows."""
        var = None if self.var is None else {p: v[mask] for p, v in self.var.items()}
        sigma = (self.sigma.copy() if var is None
                 else {p: np.sqrt(v.mean(axis=0)) for p, v in var.items()})
        return Library(self.theta[mask], self.shape[mask], {p: f[mask] for p, f in self.feat.items()},
                       sigma, {t: v[mask] for t, v in self.success.items()},
                       self.actions.copy(), self.meta.copy(), var)

    def save(self, path: str | Path) -> None:
        keys = ("feat", "sigma", "success", "actions") + (("var",) if self.var is not None else ())
        fields = {f"{key}_{k}": v for key in keys for k, v in getattr(self, key).items()}
        np.savez_compressed(path, theta=self.theta, shape=self.shape,
                            meta=json.dumps(self.meta), **fields)

    @classmethod
    def load(cls, path: str | Path) -> "Library":
        with np.load(path, allow_pickle=False) as data:
            tables = [{k: data[f"{key}_{k}"] for k in keys}
                      for key, keys in (("feat", PROBES), ("sigma", PROBES),
                                        ("success", TASKS), ("actions", TASKS))]
            var = ({p: data[f"var_{p}"] for p in PROBES}
                   if all(f"var_{p}" in data for p in PROBES) else None)
            return cls(data["theta"], data["shape"], *tables, json.loads(data["meta"].item()), var)
