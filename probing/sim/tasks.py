"""SO-101 manipulation primitives scored from simulated object trajectories."""
from itertools import product

import mujoco as mj
import numpy as np

from probing.types import TaskResult, Theta
from .controller import Controller, grasp_site, prepare_grasp, push
from .scene import make_env
from .sensors import Sensors


def action_table(task: str, cfg: dict) -> np.ndarray:
    """Return open-loop action presets in frozen row order.

    Lift columns are jaw torque (Nm), pickup peak acceleration (m/s²), and
    grasp offset (m). Push uses unloaded speed (m/s), time (s), and face
    offset (m). Carry uses grasp offset (m), signed tilt time (s, sign
    selects direction), and jaw torque (Nm). A round wall maps grasp offset
    to an antipodal diameter as described in _pinch_site.
    """
    grids = {
        "push_to_target": ((.14, .23, .35, .52, .76), (.85, 1.4, 2.0), (-.012, -.003, .006, .015)),
        "lift_place": ([1.4, 3.2], [.7, 1.5, 2.3, 3.1, 4.0, 5.0], np.linspace(-.026, .026, 5)),
        "carry_tilt": (np.linspace(-.032, .032, 9), [-.55, .55], [.70, 1.1, 1.65]),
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
    camera = Sensors(env, cfg, rng, True)
    estimate = camera.estimate()
    c = Controller(env)
    if task == "lift_place":
        margin, info = _lift_place(c, initial, estimate, action, rules, camera)
    elif task == "push_to_target":
        margin, info = _push_to_target(c, initial, estimate, action, rules)
    else:
        margin, info = _carry_tilt(c, initial, estimate, action, rules)
    return TaskResult(task, action_index, bool(margin > 0), float(margin), info)


def _push_to_target(c: Controller, initial: np.ndarray, estimate: np.ndarray,
                    action: np.ndarray, rules: dict) -> tuple[float, dict]:
    env, d = c.env, c.d
    speed, duration, offset = action
    push(c, estimate, offset, speed * duration, duration, velocity_drive=True)
    error = np.linalg.norm(d.xpos[env.obj, :2] - initial[:2] - [rules["target_dist"], 0])
    mat = d.xmat[env.obj]
    yaw = abs(np.arctan2(mat[3], mat[0]))
    margin = min(1-error/rules["pos_tol"], 1-yaw/rules["yaw_tol"])
    info = dict(position_error=error, yaw=yaw)
    return margin, info


def _bottom(c: Controller) -> float:
    """World height of the lowest shell point, including object tilt."""
    env = c.env
    z = c.d.xmat[env.obj].reshape(3, 3)[2]
    if env.spec["type"] == "cylinder":
        radius = env.size[0] * np.linalg.norm(z[:2]) + env.size[2] * abs(z[2])
    else:
        radius = env.size @ np.abs(z)
    return c.d.xpos[env.obj, 2] - radius


def _lift_place(c: Controller, initial: np.ndarray, estimate: np.ndarray,
                action: np.ndarray, rules: dict, camera: Sensors) -> tuple[float, dict]:
    """Compliant pickup followed by a taught relative transfer and lowering stroke.

    Every command uses the same 0.22 kg nominal gravity preload. At fixed
    pickup duration, peak acceleration sets the minimum-jerk stroke length.
    Servo compliance and actual payload determine attained pickup height.
    The taught transfer starts at the encoder-measured endpoint and lowers
    by 45 mm. Insufficient elevation can drag the shell. Excess elevation can cause a drop.
    """
    env, d, m = c.env, c.d, c.m
    effort, acceleration, offset_x = action
    site = _pinch_site(c, estimate, offset_x)
    prepare_grasp(c, site, 3.2)
    c.effort(effort)
    duration = .40
    stroke = acceleration * duration**2 * np.sqrt(3) / 10
    offset = np.array([-.045, .045, 0.])

    def relative() -> np.ndarray:
        return d.site_xmat[env.site].reshape(3, 3).T @ (d.xpos[env.obj] - d.site_xpos[env.site])

    reference = relative()
    slip = []

    def track() -> None:
        slip.append(np.linalg.norm(relative() - reference))

    c.observe = track
    start = d.site_xpos[env.site].copy()
    jac = np.zeros((3, m.nv))
    n = max(1, round(duration / c.dt))
    with c.arm_torque_mode(damping=.18) as command:
        for i in range(n + max(1, round(.48/c.dt))):
            u = min((i+1)/n, 1.)
            goal = start + [0, 0, stroke * u**3*(10+u*(-15+6*u))]
            mj.mj_jacSite(m, d, jac, None, env.site)
            velocity = jac[:, :4] @ d.qvel[:4]
            force = (goal - d.site_xpos[env.site]) * [1100., 1100., 65.] - [58., 58., 18.]*velocity
            force[2] += .22*9.81 + 18.*stroke*30*u**2*(1-u)**2/duration
            torque = jac[:, :4].T @ force + d.qfrc_bias[:4] + m.dof_damping[:4]*d.qvel[:4]
            torque[1:4] += 8.*(np.pi/2 - sum(d.qpos[1:4])) - .8*sum(d.qvel[1:4])
            command[:] = torque
            mj.mj_step(m, d, nstep=c.substeps)
            track()

    pickup = d.site_xpos[env.site].copy()
    c.command = d.qpos[:6].copy()
    c.command[5] = -.13
    heights = []

    def carry() -> None:
        track()
        heights.append(_bottom(c))

    c.observe = carry
    c.move(.46, pickup + offset)
    c.move(.12)
    c.observe = track
    lower = pickup + offset - [0., 0., .045]
    # Camera registration corrects lateral pickup and wrist-yaw displacement.
    # Vertical lowering remains the same taught stroke for every action.
    lower[:2] += estimate[:2] + offset[:2] - camera.estimate()[:2]
    c.move(.40, lower)
    c.move(.10)
    release = _bottom(c)
    c.observe = None
    c.effort(3.35)
    c.move(.22, opening=1.45)
    placed_at = d.time
    c.move(.26, pickup + offset)
    c.move(.18)
    error = np.linalg.norm(d.xpos[env.obj] - initial - offset)
    upright = d.xmat[env.obj, 8]
    minimum_upright = np.cos(.6)
    margin = min((upright-minimum_upright)/(1-minimum_upright),
                 1-error/rules["place_tol"], min(heights)/.014-1, 1-max(slip)/.025,
                 1-release/.008, 1-placed_at/rules["time_limit"])
    return margin, dict(position_error=error, clearance=min(heights), release_height=release,
                        elapsed=placed_at, slip=max(slip), upright_cosine=upright)


def _pinch_site(c: Controller, estimate: np.ndarray, offset: float) -> np.ndarray:
    """Choose a face position or an antipodal diameter on the curved bottle."""
    env = c.env
    if env.spec["type"] == "cylinder":
        # On a round wall the antipodal contacts must pass through the circle
        # centre. Select the azimuth of that diameter via wrist roll.
        angle = offset / .032 * 1.55 - .30
        c.roll_bias = angle
        site = estimate + [(env.size[1]-.0031)*np.sin(angle),
                           -(env.size[1]-.0031)*np.cos(angle), -.005]
    else:
        site = grasp_site(env, estimate) + [offset, 0., -.006]
    return site


def _carry_tilt(c: Controller, initial: np.ndarray, estimate: np.ndarray,
                action: np.ndarray, rules: dict) -> tuple[float, dict]:
    env, d = c.env, c.d
    offset, duration, effort = action
    site = _pinch_site(c, estimate, offset)
    prepare_grasp(c, site, 2.5)
    c.effort(effort)
    up = site + [-.014, 0., .050]
    hand = env.model.body("gripper").id

    def relative() -> np.ndarray:
        return d.xmat[hand].reshape(3, 3).T @ d.xmat[env.obj].reshape(3, 3)

    reference = relative()
    hand_to_object = d.xmat[hand].reshape(3, 3).T @ (d.xpos[env.obj] - d.xpos[hand])
    translations = []
    start_axis = d.xmat[env.obj].reshape(3, 3)[:, 2].copy()
    slips, torques, heights = [], [], []

    def track() -> None:
        cos_angle = (np.trace(reference.T @ relative()) - 1) / 2
        slips.append(np.arccos(np.clip(cos_angle, -1, 1)))
        current = d.xmat[hand].reshape(3, 3).T @ (d.xpos[env.obj] - d.xpos[hand])
        translations.append(np.linalg.norm(current - hand_to_object))
        torques.append(abs(d.actuator_force[3]))
        heights.append(d.xpos[env.obj, 2] - initial[2])

    c.observe = track
    c.move(.42, up)
    c.move(.36)
    heights.clear()
    c.move(abs(duration), up + [-.016, .018, 0.], pitch=np.sign(duration)*(rules["tilt_angle"] + .04))
    c.move(.36)
    tilt = np.arccos(np.clip(start_axis @ d.xmat[env.obj].reshape(3, 3)[:, 2], -1, 1))
    steady = np.mean(torques[-max(1, round(.18/c.dt)):])
    margin = min(1-max(slips)/rules["max_slip_rot"], min(heights)/.020-1, 1-max(translations)/.025,
                 (tilt + .06)/rules["tilt_angle"]-1)
    info = dict(slip_rot=max(slips), tilt=tilt, clearance=min(heights),
                holding_torque=steady, slip_dist=max(translations))
    return margin, info
