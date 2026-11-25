"""Fixed evaluation hardware, with a deterministic mismatch sweep."""
import math

from probing.types import load_config


def gap_config(level: float = 1.0) -> dict:
    """Scale relative multipliers geometrically and additive errors linearly.

    Discrete latency rounds half up, and the alternate cone engages at level
    one. The full config is fixed across episodes. Reset and sensor noise
    still follow the generator supplied to each rollout.
    """
    if not math.isfinite(level) or level < 0:
        raise ValueError("gap level must be finite and nonnegative")
    if level == 0:
        return load_config()
    cfg = load_config("reality_gap")
    if level == 1:
        return cfg
    actuator = cfg["gap"]["actuator"]
    actuator["backlash_deg"] *= level
    actuator["delay_steps"] = math.floor(actuator["delay_steps"] * level + .5)
    for key in ("damping_scale", "frictionloss_scale"):
        actuator[key] **= level
    sensing = cfg["gap"]["sensing"]
    sensing["load_scale"] = [x**level for x in sensing["load_scale"]]
    sensing["load_bias"] = [x*level for x in sensing["load_bias"]]
    for key in ("joint_pos_noise_scale", "obj_pos_noise_scale", "obj_yaw_noise_scale"):
        sensing[key] **= level
    contact = cfg["gap"]["contact"]
    sim = cfg["sim"]
    for key, default in (("solref", [.008, 1.]), ("solimp", [.95, .99, .001])):
        baseline = sim.get(key, default)
        contact[key] = [n*(x/n)**level for n, x in zip(baseline, contact[key])]
    baseline = sim.get("impratio", 5.)
    contact["impratio"] = baseline*(contact["impratio"]/baseline)**level
    if level < 1:
        contact["cone"] = sim.get("cone", "elliptic")
    return cfg
