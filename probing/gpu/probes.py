"""Batched canonical probes and their encoder, camera, and load summaries."""
import numpy as np

from probing.types import ProbeResult
from .batch_env import BatchEnv
from .controller import Controller, grasp_site, prepare_grasp, push
from .sensors import Sensors, resample


def probes(probe: str, shape: str, thetas: np.ndarray, seeds: np.ndarray,
           cfg: dict, noise: bool) -> list[ProbeResult]:
    """Simulate one shape and extract the frozen per-probe summaries."""
    env = BatchEnv(shape, thetas, seeds, cfg, noise)
    c = Controller(env)
    # Longest primitive (tilt) has < 5 s of moves and at most 16 rounding ticks.
    sensors = Sensors(env, cfg, noise, int(np.ceil(5/c.dt))+16)
    c.observe = sensors.sample
    pos = sensors.estimate()
    heights = None
    if probe.endswith("push"):
        offset = .8*env.size[1] if probe == "offcentre_push" else 0.
        first, last = push(c, pos, offset, .16, .80)
        seq, positions, yaw = sensors.readings()
        delta = positions[:, -6:].mean(1)-positions[:, :first].mean(1)
        features = [delta[:, 0], seq[:, first:last, 7].mean(1)]
        if probe == "centre_push":
            n = max(1, round(.18/c.dt))
            stopped = seq[:, last-n:last, :6].mean(1)
            features.append(sensors.relative(stopped, pos.cpu().numpy())[:, 0])
        else:
            angle = np.unwrap(yaw, axis=1)
            features.insert(0, angle[:, -6:].mean(1)-angle[:, :first].mean(1))
    else:
        site = grasp_site(env, pos)
        if probe == "tilt" and env.size[2] >= 2*env.size[1]:
            site -= .005
        prepare_grasp(c, site, 2.5, baseline=.42)
        c.move(.24)
        base = c.ticks
        up = site+env.tensor([0., 0., .03])
        c.move(.40, up)
        c.move(.50)
        hold = c.ticks
        heights = (env.pos[:, 2]-env.size[2]).cpu().numpy()
        if probe == "tilt":
            c.move(.34, up, pitch=-.32+np.pi/12)
            c.move(.50)
            plus = c.ticks
            c.move(.54, up, pitch=-.32-np.pi/12)
            c.move(.50)
            minus = c.ticks
        c.move(.46, site)
        c.effort(3.35)
        c.move(.25, opening=1.45)
        seq, positions, _ = sensors.readings()
        if probe == "small_lift":
            n = max(1, round(.20/c.dt))

            def relative(end):
                sl = slice(end-n, end)
                return sensors.relative(seq[:, sl, :6].mean(1), positions[:, sl].mean(1))

            empty = max(1, round(.42/c.dt))
            baseline = seq[:, max(0, empty-n):empty, 7:9].mean(1)
            loads = seq[:, hold-n:hold, 7:9].mean(1)-baseline
            features = [*loads.T, (relative(hold)-relative(base))[:, 2]]
        else:
            n = max(1, round(.38/c.dt))
            high = seq[:, plus-n:plus, 9].mean(1)
            low = seq[:, minus-n:minus, 9].mean(1)
            features = [high-low, .5*(high+low), seq[:, minus-n:minus, 8].mean(1)]
    env.check()
    cost = cfg["probes"][probe]["cost"]
    features = np.column_stack(features)
    sequences = resample(seq)
    finite = np.isfinite(features).all(1) & np.isfinite(sequences.reshape(len(sequences), -1)).all(1)
    # A diverged world returns None; the caller reruns it on the CPU reference.
    return [ProbeResult(probe, f, s, cost, {} if heights is None else {"held_height_m": float(heights[i])})
            if ok else None for i, (f, s, ok) in enumerate(zip(features, sequences, finite))]
