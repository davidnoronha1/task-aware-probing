"""Shared constants and data types. Treat as a stable interface: other modules depend on it."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent

PROBES: tuple[str, ...] = ("small_lift", "centre_push", "offcentre_push", "tilt")
ACT = "act"  # pseudo-probe: stop probing and execute the task
TASKS: tuple[str, ...] = ("lift_place", "push_to_target", "carry_tilt")
THETA_NAMES: tuple[str, ...] = ("mass", "friction", "com_x", "com_y")

# Raw probe sequences (input to the GRU belief): fixed length, fixed channels.
SEQ_LEN = 64            # resampled time steps per probe
SEQ_CHANNELS = 12       # 6 noisy joint positions + 6 noisy load readings (SO-101 servo order)
JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)


def load_config(name: str = "nominal") -> dict:
    with open(ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Theta:
    """Hidden physical properties of one object instance."""
    mass: float
    friction: float
    com_x: float
    com_y: float
    shape: str = "box"

    def vec(self) -> np.ndarray:
        return np.array([self.mass, self.friction, self.com_x, self.com_y], dtype=np.float64)

    @staticmethod
    def from_vec(v, shape: str = "box") -> "Theta":
        return Theta(float(v[0]), float(v[1]), float(v[2]), float(v[3]), shape)


@dataclass
class ProbeResult:
    probe: str
    features: np.ndarray            # (F_probe,) summary features (noisy unless noise-free requested)
    seq: np.ndarray                 # (SEQ_LEN, SEQ_CHANNELS) raw noisy sequence
    cost: float
    info: dict = field(default_factory=dict)  # debugging extras (true slip, etc.)


@dataclass
class TaskResult:
    task: str
    action_index: int
    success: bool
    margin: float                   # signed slack; >0 success, larger = more robust
    info: dict = field(default_factory=dict)
