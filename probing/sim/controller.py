"""Five-axis resolved-rate IK and sampled SO-101 position servo commands."""
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import mujoco as mj
import numpy as np

from .scene import Env
from .render import recording_step


class Controller:
    def __init__(self, env: Env, observe: Callable | None = None):
        self.env = env
        self.m, self.d = env.model, env.data
        self.observe = observe
        wrapped = recording_step(env, self.step)
        if wrapped is not None:
            self.step = wrapped
        self.roll_bias = 0.
        self.substeps = max(1, round(1 / (env.sim["control_hz"] * self.m.opt.timestep)))
        self.dt = self.substeps * self.m.opt.timestep
        self.command = self.d.qpos[:6].copy()
        actuator = env.sim.get("actuator", {})
        self.backlash = np.deg2rad(actuator.get("backlash_deg", 0.))
        self.delay = actuator.get("delay_steps", 0)
        self.pending = deque([self._packet()] * self.delay) if self.delay else deque()
        self.engaged = self.command.copy()

    def _packet(self) -> tuple[np.ndarray, ...]:
        """Snapshot a control tick, including mode, torque and effort limits."""
        return (self.d.ctrl.copy(), self.m.actuator_gainprm[:, 0].copy(),
                self.m.actuator_biasprm[:, :3].copy(), self.m.actuator_forcerange.copy())

    def _install(self, packet: tuple[np.ndarray, ...]) -> None:
        targets, gains, biases, limits = packet
        self.d.ctrl[:] = targets
        self.m.actuator_gainprm[:, 0] = gains
        self.m.actuator_biasprm[:, :3] = biases
        self.m.actuator_forcerange[:] = limits

    def step(self) -> None:
        """Advance one control tick, transporting commands across mode boundaries."""
        if not (self.delay or self.backlash):
            mj.mj_step(self.m, self.d, nstep=self.substeps)
            return
        requested = self._packet()
        self.pending.append(requested)
        positions, gain, bias, limits = self.pending.popleft()
        servo = gain != 0
        self.engaged[servo] = np.clip(self.engaged[servo], positions[servo] - self.backlash,
                                      positions[servo] + self.backlash)
        try:
            self._install((np.where(servo, self.engaged, positions), gain, bias, limits))
            mj.mj_step(self.m, self.d, nstep=self.substeps)
        finally:
            self._install(requested)

    def ik(self, xyz: np.ndarray, pitch: float = 0., roll: float = 0.) -> np.ndarray:
        """Position the site with downward tool pitch and controllable wrist roll."""
        k = self.env.kin
        q = np.array([0., -.35, .85, 1.07, 1.52])
        limits = self.m.jnt_range[:5]
        jac = np.empty((3, self.m.nv))
        best_q, best_error = q.copy(), np.inf
        for _ in range(32):
            k.qpos[:5] = q
            mj.mj_kinematics(self.m, k)
            mj.mj_comPos(self.m, k)
            mj.mj_jacSite(self.m, k, jac, None, self.env.site)
            residual = np.r_[xyz - k.site_xpos[self.env.site],
                             .1 * (np.pi/2 + pitch - sum(q[1:4])), .1 * (1.5221 + self.roll_bias + roll - q[4])]
            error = np.linalg.norm(residual)
            if error < best_error:
                best_q, best_error = q.copy(), error
            if error < 2e-6:
                break
            j = np.vstack((jac[:, :5], [0., .1, .1, .1, 0.], [0., 0., 0., 0., .1]))
            delta = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(5), residual)
            q = np.clip(q + np.clip(delta, -.3, .3), limits[:, 0], limits[:, 1])
        return best_q

    def start(self, xyz: np.ndarray, opening: float) -> None:
        """Canonical pre-approach pose, established before the rollout clock starts."""
        self.command = np.r_[self.ik(xyz), opening]
        self.d.qpos[:6] = self.d.ctrl[:] = self.command
        mj.mj_forward(self.m, self.d)
        self.engaged = self.command.copy()
        if self.delay:
            self.pending = deque([self._packet()] * self.delay)

    def effort(self, torque: float) -> None:
        self.m.actuator_forcerange[5] = [-torque, torque]

    @contextmanager
    def arm_torque_mode(self, damping: float) -> Iterator[np.ndarray]:
        """Expose clipped joint torque commands, restoring the cached position servos on exit."""
        gain = self.m.actuator_gainprm[:4, 0].copy()
        bias = self.m.actuator_biasprm[:4, :3].copy()
        try:
            self.m.actuator_gainprm[:4, 0] = 0.
            self.m.actuator_biasprm[:4, 1] = 0.
            self.m.actuator_biasprm[:4, 2] = -damping
            yield self.m.actuator_biasprm[:4, 0]
        finally:
            self.m.actuator_gainprm[:4, 0] = gain
            self.m.actuator_biasprm[:4, :3] = bias

    def move(self, seconds: float, xyz=None, opening=None, pitch: float = 0.) -> None:
        """Follow a minimum-jerk joint trajectory, reading sensors at control rate."""
        start = self.command.copy()
        end = start.copy()
        if xyz is not None:
            end[:5] = self.ik(xyz, pitch)
        if opening is not None:
            end[5] = opening
        n = max(1, round(seconds / self.dt))
        u = np.arange(1, n+1) / n
        for cmd in start + (u**3 * (10 + u * (-15 + 6*u)))[:, None] * (end-start):
            self.d.ctrl[:] = cmd
            self.step()
            if self.observe is not None:
                self.observe()
        self.command = end


def grasp_site(env: Env, position: np.ndarray) -> np.ndarray:
    """Centre the open fingers around the estimated object at mid-height."""
    return position + np.array([0., -(env.size[1] - .0031), .001])


def prepare_grasp(ctrl: Controller, site: np.ndarray, effort: float, baseline: float = 0.) -> None:
    ctrl.start(site + [0, 0, .03], 1.45)
    if baseline:
        ctrl.move(baseline)
    ctrl.move(.28, site)
    ctrl.effort(effort)
    ctrl.move(.28, opening=-.13)
    ctrl.move(.12)


def push(ctrl: Controller, position: np.ndarray, offset: float, distance: float,
         duration: float, velocity_drive: bool = False) -> tuple[int, int]:
    """Sweep outward with horizontal impedance or velocity control, then withdraw."""
    env = ctrl.env
    # Approximate the smooth plastic backs and rubber gripping faces using
    # the same collision boxes. Select the surface from the known approach
    # geometry. The shell/table pair still uses the sampled friction.
    if velocity_drive and (env.spec["type"] == "cylinder" or env.size[2] > .065):
        model = env.model
        pads = [model.geom(name).id for name in ("fixed_pad", "moving_pad")]
        priority = model.geom_priority[pads].copy()
        friction = model.geom_friction[pads, 0].copy()
        try:
            model.geom_priority[pads] = 2
            model.geom_friction[pads, 0] = .24 if env.spec["type"] == "cylinder" else .16
            return _stroke(ctrl, position, offset, distance, duration, velocity_drive)
        finally:
            model.geom_priority[pads] = priority
            model.geom_friction[pads, 0] = friction
    return _stroke(ctrl, position, offset, distance, duration, velocity_drive)


def _stroke(ctrl: Controller, position: np.ndarray, offset: float, distance: float,
            duration: float, velocity_drive: bool) -> tuple[int, int]:
    env, d, model = ctrl.env, ctrl.d, ctrl.m
    start = position + [-env.size[0] - .023, offset, .019 - env.size[2]]
    if env.size[2] > .065:
        start[2] -= .017
    # Two separated fingertips cradle the curved face during a bottle push.
    opening = -.13
    is_round = env.spec["type"] == "cylinder"
    tall_sweep = velocity_drive and not is_round and env.size[2] > .065
    if tall_sweep:
        opening = .19
        start[1] -= .006
    if is_round:
        opening = .66 if velocity_drive else .47
        centering = .020 if velocity_drive else .012
        start += [0., -centering - offset, -.013]
    ctrl.start(start, opening)
    ctrl.move(.14)
    first = round(d.time / ctrl.dt)
    # Cartesian impedance limits horizontal force while keeping contact low.
    # Spring deflection at sliding equilibrium measures table resistance.
    jac = np.zeros((3, model.nv))
    ticks = max(1, round(duration / ctrl.dt))
    hold = 0 if velocity_drive else max(1, round(.48 / ctrl.dt))
    speed = distance / duration * (2.2 if is_round else 1.)
    velocity_gain = 9. if tall_sweep else 8.
    with ctrl.arm_torque_mode(damping=.22) as command:
        for i in range(ticks + hold):
            u = min((i + 1) / ticks, 1.)
            goal = start + [(distance + .012) * u, 0., 0.]
            if is_round:
                # Sweep the two contacts tangentially around the bottle while
                # driving forward. The signed sweep balances eccentric loads.
                angle = offset / .017 * (.38 if velocity_drive else .95) * u
                d.ctrl[4] = ctrl.command[4] + angle
                # Local fork centre is ahead of the wrist site and left of it.
                dx, dy = .027, .012
                goal[0] += dx*(1-np.cos(angle)) - dy*np.sin(angle)
                goal[1] += dy*(1-np.cos(angle)) + dx*np.sin(angle)
            if tall_sweep:
                goal[2] += .004 * u
            mj.mj_jacSite(model, d, jac, None, env.site)
            velocity = jac[:, :4] @ d.qvel[:4]
            kx = 60. if env.size[0] > .04 else 90.
            force = (goal - d.site_xpos[env.site]) * [kx, 650., 1400.] - velocity * [13., 36., 48.]
            if velocity_drive:
                # Backdrivable velocity servo: table friction subtracts from
                # the finite drive force over the timed sweep.
                ramp = min((i + 1) * ctrl.dt / .45, 1.)
                force[0] = velocity_gain * (ramp * speed - velocity[0])
            torque = jac[:, :4].T @ force + d.qfrc_bias[:4]
            if velocity_drive:
                # Cancel calibrated arm drag so the bounded drive is available
                # at the fingertip even during long, slow sliding contact.
                torque += env.nominal_damping*d.qvel[:4]
                torque += env.nominal_frictionloss*np.tanh(d.qvel[:4]/.04)
            torque[1:4] += 5. * (np.pi/2 - d.qpos[1:4].sum()) - .55 * d.qvel[1:4].sum()
            command[:] = torque
            ctrl.step()
            if ctrl.observe is not None:
                ctrl.observe()
    last = round(d.time / ctrl.dt)
    ctrl.command[:] = d.qpos[:6]
    ctrl.move(.36, start)
    ctrl.move(.24)
    return first, last
