"""Analytic surrogate with narrow action tolerances for the decision ladder."""
from itertools import product

import numpy as np

from probing.library.store import Library, metadata
from probing.types import THETA_NAMES, load_config


def generate(n: int, rng: np.random.Generator, cfg: dict | None = None,
             shape: str = "box") -> Library:
    """Draw independent objects of one known shape from the configured prior."""
    cfg = load_config() if cfg is None else cfg
    low, high = np.array([cfg["prior"][k] for k in THETA_NAMES]).T
    theta = rng.uniform(low, high, (n, 4))
    m, mu, x, y = theta.T
    mass, friction, _, _ = ((theta - low) / (high - low)).T
    drag = m * mu
    feat = dict(small_lift=np.column_stack((m * (1 + x), .55 * m + .1 * y)),
                centre_push=np.column_stack((.08 / (1 + 6 * drag), drag)),
                offcentre_push=np.column_stack(((.012 - y) / (.15 + m) / (1 + mu), mu)),
                tilt=(x * (1 + .2 * m))[:, None])
    sigma = {p: np.array(s) for p, s in zip(feat, ([.018, .018], [.003, .015],
                                                   [.003, .065], [.0025]))}
    grid = lambda *axes: np.array(list(product(*axes)), dtype=float)
    actions = dict(lift_place=grid(np.linspace(0, 1, 6), np.linspace(0, 1, 4)),
                   push_to_target=grid(np.linspace(.08, .24, 5), [.6, .8, 1.], [-.012, 0, .012]),
                   carry_tilt=grid(np.linspace(-.03, .03, 9), [.8, 1.]))
    grip, accel = actions["lift_place"].T
    # Light objects tolerate lower grip and faster accelerations. Both excess
    # grip and insufficient grip shrink the successful handling window.
    demand = .8 * mass + .2 * (1 - friction)
    lift_error = ((grip - demand[:, None]) / .21)**2 + (
        (accel - (1 - mass[:, None])) / .42)**2
    speed, duration, offset = actions["push_to_target"].T
    travel = speed * duration / (1 + 1.6 * mu[:, None])
    push_error = ((travel - .08) / .019)**2 + ((offset - y[:, None]) / .012)**2
    point, rate = actions["carry_tilt"].T
    carry_error = ((point - x[:, None]) / .009)**2 + ((rate - 1) / .5)**2
    success = {t: .02 + .96 * np.exp(-err / 2) for t, err in
               zip(actions, (lift_error, push_error, carry_error))}
    return Library(theta, np.full(n, shape), feat, sigma, success, actions,
                   dict(metadata(cfg, None, 0), source="synthetic"))
