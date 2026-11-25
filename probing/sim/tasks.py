"""Open-loop manipulation tasks scored from simulated object trajectories."""
from itertools import product

import mujoco as mj
import numpy as np

from probing.types import TaskResult, Theta
from .controller import Controller, grasp_site, prepare_grasp, push
from .scene import make_env
from .sensors import Sensors


def action_table(task: str, cfg: dict) -> np.ndarray:
    """Columns are Nm and m/s², m/s and s and m, or m and s, respectively."""
    grids = {
        "lift_place": ([.85, 1.0, 1.15, 1.30, 1.45, 1.60, 1.8, 2.1], [.75, 1.6, 3.5, 7., 14.]),
        "push_to_target": ([.14, .23, .34], [.24, .36, .48], [-.024, -.012, 0., .012, .024]),
        "carry_tilt": ([-.03, -.02, -.01, 0., .01, .02, .03], [.22, .35, .50, .70]),
    }
    return np.array(list(product(*grids[task])))


def run_task(task: str, action_index: int, theta: Theta, rng: np.random.Generator,
             cfg: dict) -> TaskResult:
    """Positive minimum normalized slack means all task constraints were met."""
    actions = action_table(task, cfg)
    if not 0 <= action_index < len(actions):
        raise IndexError(action_index)
    action = actions[action_index]
    rules = cfg["tasks"][task]
    env = make_env(theta.shape, cfg)
    env.set_theta(theta)
    env.reset(rng)
    initial = env.data.xpos[env.obj].copy()
    estimate = Sensors(env, cfg, rng, True).estimate()
    c = Controller(env)
    execute = {"push_to_target": _push_to_target, "lift_place": _lift_place, "carry_tilt": _carry_tilt}
    margin, info = execute[task](c, initial, estimate, action, rules)
    return TaskResult(task, action_index, bool(margin > 0), float(margin), info)


def _push_to_target(c: Controller, initial: np.ndarray, estimate: np.ndarray,
                    action: np.ndarray, rules: dict) -> tuple[float, dict]:
    env, d = c.env, c.d
    speed, duration, offset = action
    # A torque-limited sweep lets a high-friction payload slow the stroke.
    prior_limits = env.model.actuator_forcerange[1:3].copy()
    try:
        env.model.actuator_forcerange[1:3] = [-1.6, 1.6]
        push(c, estimate, offset, speed * duration, duration)
    finally:
        env.model.actuator_forcerange[1:3] = prior_limits
    error = np.linalg.norm(d.xpos[env.obj, :2] - initial[:2] - [rules["target_dist"], 0])
    mat = d.xmat[env.obj]
    yaw = abs(np.arctan2(mat[3], mat[0]))
    margin = min(1-error/rules["pos_tol"], 1-yaw/rules["yaw_tol"])
    info = dict(position_error=error, yaw=yaw)
    return margin, info


def _lift_place(c: Controller, initial: np.ndarray, estimate: np.ndarray,
                action: np.ndarray, rules: dict) -> tuple[float, dict]:
    env, d = c.env, c.d
    effort, acceleration = action
    site = grasp_site(env, estimate)
    prepare_grasp(c, site, effort)
    up = site + [0., 0., .045]
    # Peak acceleration of a minimum-jerk stroke is (10/sqrt(3))*L/T².
    travel = np.sqrt(10/np.sqrt(3) * .045 / acceleration)

    def position_in_hand() -> np.ndarray:
        return d.site_xmat[env.site].reshape(3, 3).T @ (d.xpos[env.obj] - d.site_xpos[env.site])

    grasped = position_in_hand()
    slip_trace = []

    def track_slip() -> None:
        slip_trace.append(np.linalg.norm(position_in_hand() - grasped))

    c.observe = track_slip
    c.move(travel, up)
    c.move(.12)
    clearance = d.xpos[env.obj, 2] - initial[2]
    path_heights = []

    def track_carry() -> None:
        track_slip()
        path_heights.append(d.xpos[env.obj, 2] - initial[2])

    c.observe = track_carry
    offset = np.array([-.050, .054, 0.])
    # Compliant transport and lowering limit impact at placement. Each
    # grip preset carries a matching nominal gravity compensation.
    m = env.model
    gains = m.actuator_gainprm[1:3, 0].copy()
    bias = m.actuator_biasprm[1:3, :3].copy()
    try:
        kp = rules.get("place_stiffness", 2.2)
        m.actuator_biasprm[1:3, 2] = -.38
        m.actuator_gainprm[1:3, 0] = kp
        m.actuator_biasprm[1:3, 1] = -kp
        payload = max(0., (effort - .90) / 2.6)

        def compensate(target: np.ndarray) -> None:
            # Static, nominal arm gravity and the grip preset's payload.
            # The free object has no direct joint-bias term on the robot.
            k = env.kin
            k.qpos[:5] = c.ik(target)
            k.qpos[5] = d.qpos[5]
            k.qvel[:] = 0.
            mj.mj_forward(m, k)
            jac = np.zeros((3, m.nv))
            mj.mj_jacSite(m, k, jac, None, env.site)
            m.actuator_biasprm[1:3, 0] = k.qfrc_bias[1:3] + payload * 9.81 * jac[2, 1:3]

        across = up + offset
        compensate(across)
        c.move(travel, across)
        c.move(.18)
        c.observe = track_slip
        lower = site + offset
        compensate(lower)
        c.move(travel, lower)
        c.move(.36)
        release_height = d.xpos[env.obj, 2] - initial[2]
        c.observe = None
        c.effort(3.35)
        c.move(.22, opening=1.45)
        placed_at = d.time
    finally:
        m.actuator_biasprm[1:3, :3] = bias
        m.actuator_gainprm[1:3, 0] = gains
    c.move(.20, up + offset)
    c.move(.12)
    error = np.linalg.norm(d.xpos[env.obj] - initial - offset)
    clearance = min(clearance, min(path_heights))
    margin = min(1-error/rules["place_tol"], clearance/.025-1, 1-max(slip_trace)/.025,
                 1-release_height/.012, 1-placed_at/rules["time_limit"])
    info = dict(position_error=error, clearance=clearance, elapsed=placed_at,
                release_height=release_height, slip=max(slip_trace))
    return margin, info


def _carry_tilt(c: Controller, initial: np.ndarray, estimate: np.ndarray,
                action: np.ndarray, rules: dict) -> tuple[float, dict]:
    env, d = c.env, c.d
    offset, duration = action
    site = grasp_site(env, estimate) + [offset, 0., 0.]
    prepare_grasp(c, site, 2.5)
    up = site + [0., 0., .042]
    hand = env.model.body("gripper").id

    def relative() -> np.ndarray:
        return d.xmat[hand].reshape(3, 3).T @ d.xmat[env.obj].reshape(3, 3)

    reference = relative()
    start_axis = d.xmat[env.obj].reshape(3, 3)[:, 2].copy()
    slips, torques, heights = [], [], []

    def track() -> None:
        cos_angle = (np.trace(reference.T @ relative()) - 1) / 2
        slips.append(np.arccos(np.clip(cos_angle, -1, 1)))
        torques.append(abs(d.actuator_force[3]))
        heights.append(d.xpos[env.obj, 2] - initial[2])

    c.observe = track
    c.move(.42, up)
    c.move(.36)
    upright_torque = np.mean(torques[-max(1, round(.10/c.dt)):])
    heights.clear()
    c.move(duration, up + [-.016, .018, 0.], pitch=-rules["tilt_angle"])
    c.move(.36)
    tilt = np.arccos(np.clip(start_axis @ d.xmat[env.obj].reshape(3, 3)[:, 2], -1, 1))
    steady = np.mean(torques[-max(1, round(.18/c.dt)):])
    cap = rules.get("upright_torque_limit", .030)
    margin = min(1-max(slips)/rules["max_slip_rot"], min(heights)/.020-1,
                 (tilt + .06)/rules["tilt_angle"]-1, 1-upright_torque/cap)
    info = dict(slip_rot=max(slips), tilt=tilt, clearance=min(heights),
                holding_torque=steady, upright_torque=upright_torque)
    return margin, info
