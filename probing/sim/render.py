"""Offline capture of visual poses at control ticks, independent of sensor sampling."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .scene import Env

_capture: ContextVar[list[np.ndarray] | None] = ContextVar("render_poses", default=None)


@contextmanager
def capture_poses() -> Iterator[list[np.ndarray]]:
    """Record joint and free-body poses for one primitive in the current context."""
    poses = []
    token = _capture.set(poses)
    try:
        yield poses
    finally:
        _capture.reset(token)


def recording_step(env: Env, step: Callable[[], None]) -> Callable[[], None] | None:
    """Wrap a control tick only during capture, including the initial and final pose."""
    poses = _capture.get()
    if poses is None:
        return None

    def advance() -> None:
        if not poses:
            poses.append(env.data.qpos.copy())
        step()
        poses.append(env.data.qpos.copy())

    return advance
