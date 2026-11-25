"""Five-axis resolved-rate IK and sampled SO-101 position servo commands."""
from collections.abc import Callable

import mujoco as mj
import numpy as np

from .scene import Env


class Controller:
    def __init__(self, env: Env, observe: Callable | None = None):
        self.env = env
        self.m, self.d = env.model, env.data
        self.observe = observe
        self.substeps = max(1, round(1 / (env.sim["control_hz"] * self.m.opt.timestep)))
        self.dt = self.substeps * self.m.opt.timestep
        self.command = self.d.qpos[:6].copy()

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
                             .1 * (np.pi/2 + pitch - sum(q[1:4])), .1 * (1.5221 + roll - q[4])]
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

    def effort(self, torque: float) -> None:
        self.m.actuator_forcerange[5] = [-torque, torque]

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
            mj.mj_step(self.m, self.d, nstep=self.substeps)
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
         duration: float) -> tuple[int, int]:
    """Push radially outward using closed fingers, withdraw, and allow settling."""
    # Place the narrow tip near the specified point on the proximal face.
    start = position + [-ctrl.env.size[0] - .021, offset, -.009]
    ctrl.start(start, -.13)
    ctrl.move(.14)
    first = round(ctrl.d.time / ctrl.dt)
    ctrl.move(duration, start + [distance + .012, 0., 0.])
    last = round(ctrl.d.time / ctrl.dt)
    ctrl.move(.20, start)
    ctrl.move(.22)
    return first, last
