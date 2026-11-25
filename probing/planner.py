"""Task-action planning on a property library."""
from typing import Protocol
import numpy as np

from probing.library.store import Library


class WeightedBelief(Protocol):
    weights: np.ndarray


def plan(belief: WeightedBelief, task: str, lib: Library) -> tuple[int, float]:
    values = belief.weights @ lib.success[task]
    i = int(values.argmax())
    return i, float(values[i])


def oracle(true_index: int, task: str, lib: Library) -> tuple[int, float]:
    values = lib.success[task][true_index]
    i = int(values.argmax())
    return i, float(values[i])
