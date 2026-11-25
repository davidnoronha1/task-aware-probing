"""Canonical probes. Summaries use only encoder, servo load and camera readings."""
import numpy as np

from probing.types import ProbeResult, Theta
from .controller import Controller, grasp_site, prepare_grasp, push
from .scene import make_env
from .sensors import Sensors, resample


def feature_dim(probe: str) -> int:
    """Number of camera and servo summaries for the specified probe."""
    return {"small_lift": 3, "centre_push": 3, "offcentre_push": 3, "tilt": 3}[probe]


def run_probe(probe: str, theta: Theta, rng: np.random.Generator,
              cfg: dict, noise: bool = True) -> ProbeResult:
    """Reset, approach at the estimated pose, and execute one scripted probe."""
    feature_dim(probe)
    env = make_env(theta.shape, cfg)
    env.set_theta(theta)
    env.reset(rng, noise)
    sensors = Sensors(env, cfg, rng, noise)
    c = Controller(env, sensors.sample)
    pos = sensors.estimate()
    info = {}
    if probe.endswith("push"):
        offset = .8 * env.size[1] if probe == "offcentre_push" else 0.
        first, last = push(c, pos, offset, .16, .80)
        seq, positions, yaw = sensors.readings()
        delta = positions[-6:].mean(0) - positions[:first].mean(0)
        features = [delta[0], seq[first:last, 7].mean()]
        if probe == "centre_push":
            # Reaction under horizontal impedance during the final stationary
            # command is visible in the encoder displacement of the hand.
            n = max(1, round(.18/c.dt))
            stopped = seq[last-n:last, :6].mean(0)
            features.append(sensors.relative(stopped, pos)[0])
        if probe == "offcentre_push":
            angle = np.unwrap(yaw)
            features.insert(0, angle[-6:].mean() - angle[:first].mean())
    else:
        site = grasp_site(env, pos)
        if probe == "tilt" and env.size[2] >= 2 * env.size[1]:
            # The pad midpoint is forward and above the commanded site. Centre
            # it on the shell and leave fixed-pad clearance on descent so the
            # tall object stays upright until the moving jaw closes.
            site += [-.005, -.005, -.005]
        prepare_grasp(c, site, 2.5, baseline=.42)
        c.move(.24)
        base = len(sensors.frames)
        up = site + [0., 0., .03]
        c.move(.40, up)
        c.move(.50)
        hold = len(sensors.frames)
        info["held_height_m"] = float(env.data.xpos[env.obj, 2] - env.size[2])
        if probe == "tilt":
            # Bias the wrist forward to keep both +/-15 degree endpoints reachable.
            middle = -.32
            c.move(.34, up, pitch=middle + np.pi/12)
            c.move(.50)
            plus = len(sensors.frames)
            c.move(.54, up, pitch=middle - np.pi/12)
            c.move(.50)
            minus = len(sensors.frames)
        c.move(.46, site)
        c.effort(3.35)
        c.move(.25, opening=1.45)
        seq, positions, _ = sensors.readings()
        n = max(1, round(.20 / c.dt))
        if probe == "small_lift":
            def relative(end: int) -> np.ndarray:
                sl = slice(end-n, end)
                return sensors.relative(seq[sl, :6].mean(0), positions[sl].mean(0))
            empty = max(1, round(.42 / c.dt))
            baseline = seq[max(0, empty-n):empty, 7:9].mean(0)
            loads = seq[hold-n:hold, 7:9].mean(0) - baseline
            features = [*loads, (relative(hold) - relative(base))[2]]
        else:
            n = max(1, round(.38 / c.dt))
            high = seq[plus-n:plus, 9].mean()
            low = seq[minus-n:minus, 9].mean()
            features = [high-low, .5*(high+low), seq[minus-n:minus, 8].mean()]
    return ProbeResult(probe, np.asarray(features), resample(seq), cfg["probes"][probe]["cost"], info)
