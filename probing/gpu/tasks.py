"""Batched manipulation tasks, scored from the shell and gripper trajectories."""
from collections import deque
import math

import numpy as np
import torch
import warp as wp

from probing.sim.tasks import action_table
from probing.types import TaskResult
from .batch_env import BatchEnv
from .controller import Controller, grasp_site, jerk, mv, prepare_grasp, push
from .sensors import Sensors


def _pinch_site(c, estimate, offset):
    env = c.env
    if env.spec["type"] == "cylinder":
        angle = offset / .032 * 1.55 - .30
        c.roll_bias = angle
        radius = env.size[1] - .0031
        site = estimate.clone()
        site[:, 0] += radius * angle.sin()
        site[:, 1] -= radius * angle.cos()
        site[:, 2] -= .005
        return site
    site = grasp_site(env, estimate)
    site[:, 0] += offset
    site[:, 2] -= .006
    return site


def _bottom(env):
    z = env.rot[:, 2]
    if env.spec["type"] == "cylinder":
        radius = env.size[0]*z[:, :2].norm(dim=1) + env.size[2]*z[:, 2].abs()
    else:
        radius = z.abs() @ env.tensor(env.size)
    return env.pos[:, 2] - radius


def _lift(c, initial, estimate, action, rules, camera):
    env = c.env
    effort, acceleration, offset_x = action.T
    site = _pinch_site(c, estimate, offset_x)
    prepare_grasp(c, site, 3.2)
    c.effort(effort)
    duration = .40
    stroke = acceleration * duration**2 * math.sqrt(3)/10
    offset = env.tensor([-.045, .045, 0.])
    axes = wp.to_torch(env.d.site_xmat)[:, env.site].transpose(1, 2)

    def relative():
        return mv(axes, env.pos-env.site_pos)

    reference = relative()
    slip = torch.zeros_like(stroke)

    def track():
        torch.maximum(slip, (relative()-reference).norm(dim=1), out=slip)

    c.observe = track
    start = env.site_pos.clone()
    kp = env.tensor([1100., 1100., 65.])
    kd = env.tensor([58., 58., 18.])
    n = max(1, round(duration/c.dt))
    with c.arm_torque_mode(.18) as command:
        for i in range(n + max(1, round(.48/c.dt))):
            u = min((i+1)/n, 1.)
            goal = start.clone()
            goal[:, 2] += stroke*jerk(u)
            jac = env.jac(env.d)[:, :, :4]
            v = env.v[:, :4]
            force = (goal-env.site_pos)*kp - kd*mv(jac, v)
            force[:, 2] += .22*9.81 + 18*stroke*30*u**2*(1-u)**2/duration
            torque = mv(jac.transpose(1, 2), force) + env.bias[:, :4] + env.nominal_damping*v
            torque[:, 1:4] += (8*(math.pi/2-env.q[:, 1:4].sum(1))-.8*v[:, 1:4].sum(1))[:, None]
            command.copy_(torque)
            c.step()

    pickup = env.site_pos.clone()
    c.command.copy_(env.q[:, :6])
    c.command[:, 5] = -.13
    clearance = torch.full_like(stroke, math.inf)

    def carry():
        track()
        torch.minimum(clearance, _bottom(env), out=clearance)

    c.observe = carry
    c.move(.46, pickup+offset)
    c.move(.12)
    c.observe = track
    lower = pickup+offset-env.tensor([0., 0., .045])
    lower[:, :2] += estimate[:, :2]+offset[:2]-camera.estimate()[:, :2]
    c.move(.40, lower)
    c.move(.10)
    release = _bottom(env)
    c.observe = None
    c.effort(3.35)
    c.move(.22, opening=1.45)
    elapsed = torch.full_like(stroke, c.ticks*c.dt)
    c.move(.26, pickup+offset)
    c.move(.18)
    error = (env.pos-initial-offset).norm(dim=1)
    upright = env.rot[:, 2, 2]
    minimum = math.cos(.6)
    margin = torch.stack(((upright-minimum)/(1-minimum), 1-error/rules["place_tol"],
                          clearance/.014-1, 1-slip/.025, 1-release/.008,
                          1-elapsed/rules["time_limit"])).amin(0)
    return margin, dict(position_error=error, clearance=clearance, release_height=release,
                        elapsed=elapsed, slip=slip, upright_cosine=upright)


def _carry(c, initial, estimate, action, rules, duration):
    env = c.env
    offset, _, effort = action.T
    site = _pinch_site(c, estimate, offset)
    prepare_grasp(c, site, 2.5)
    c.effort(effort)
    up = site+env.tensor([-.014, 0., .050])
    hand_axes = wp.to_torch(env.d.xmat)[:, env.hand].transpose(1, 2)
    hand = wp.to_torch(env.d.xpos)[:, env.hand]
    reference = hand_axes @ env.rot
    translation = mv(hand_axes, env.pos-hand)
    axis = env.rot[:, :, 2].clone()
    slips = torch.zeros_like(offset)
    dist = torch.zeros_like(offset)
    clearance = torch.full_like(offset, math.inf)
    torques = deque(maxlen=max(1, round(.18/c.dt)))

    def track():
        trace = (reference*(hand_axes @ env.rot)).sum((1, 2))
        torch.maximum(slips, ((trace-1)/2).clamp(-1, 1).acos(), out=slips)
        torch.maximum(dist, (mv(hand_axes, env.pos-hand)-translation).norm(dim=1), out=dist)
        torch.minimum(clearance, env.pos[:, 2]-initial[:, 2], out=clearance)
        torques.append(env.force[:, 3].abs())

    c.observe = track
    c.move(.42, up)
    c.move(.36)
    clearance.fill_(math.inf)
    c.move(abs(duration), up+env.tensor([-.016, .018, 0.]),
           pitch=math.copysign(rules["tilt_angle"]+.04, duration))
    c.move(.36)
    tilt = (axis*env.rot[:, :, 2]).sum(1).clamp(-1, 1).acos()
    margin = torch.stack((1-slips/rules["max_slip_rot"], clearance/.020-1,
                          1-dist/.025, (tilt+.06)/rules["tilt_angle"]-1)).amin(0)
    return margin, dict(slip_rot=slips, tilt=tilt, clearance=clearance,
                        holding_torque=torch.stack(tuple(torques)).mean(0), slip_dist=dist)


def tasks(task: str, shape: str, thetas: np.ndarray, indices: np.ndarray,
          seeds: np.ndarray, cfg: dict) -> list[TaskResult]:
    """Roll out actions with a shared tick schedule and scatter their scores."""
    actions = action_table(task, cfg)[indices]
    schedule = actions[:, 1] if task != "lift_place" else np.zeros(len(indices))
    results = [None]*len(indices)
    for duration in np.unique(schedule):
        rows = np.flatnonzero(schedule == duration)
        env = BatchEnv(shape, thetas[rows], seeds[rows], cfg, True, drive=task == "push_to_target")
        c = Controller(env)
        initial = env.pos.clone()
        camera = Sensors(env, cfg, True)
        estimate = camera.estimate()
        rules = cfg["tasks"][task]
        action = env.tensor(actions[rows])
        if task == "push_to_target":
            push(c, estimate, action[:, 2], action[:, 0]*duration, duration, velocity_drive=True)
            error = (env.pos[:, :2]-initial[:, :2]-env.tensor([rules["target_dist"], 0.])).norm(dim=1)
            yaw = torch.atan2(env.rot[:, 1, 0], env.rot[:, 0, 0]).abs()
            margin = torch.minimum(1-error/rules["pos_tol"], 1-yaw/rules["yaw_tol"])
            info = dict(position_error=error, yaw=yaw)
        elif task == "lift_place":
            margin, info = _lift(c, initial, estimate, action, rules, camera)
        else:
            margin, info = _carry(c, initial, estimate, action, rules, duration)
        env.check()
        values = torch.stack((margin, *info.values()), 1).cpu().numpy()
        finite = np.isfinite(values).all(1)
        values = values.tolist()
        for row, ok, (slack, *metrics) in zip(rows, finite, values):
            # A diverged world returns None; the caller reruns it on the CPU reference.
            results[row] = (TaskResult(task, int(indices[row]), slack > 0, slack, dict(zip(info, metrics)))
                            if ok else None)
    return results
