"""Batched position, impedance and velocity control at the SO-101 control clock."""
from collections import deque
from contextlib import contextmanager
import math

import mujoco_warp as mjw
import torch
import warp as wp


def mv(matrix, vector):
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def jerk(u):
    return u**3 * (10 + u * (-15 + 6*u))


class Controller:
    def __init__(self, env, observe=None):
        self.env, self.observe = env, observe
        timestep = env.sim["timestep"]
        self.substeps = max(1, round(1 / (env.sim["control_hz"] * timestep)))
        self.dt = self.substeps * timestep
        self.ticks = 0
        self.command = env.q[:, :6].clone()
        self.roll_bias = 0.
        self.gains = wp.to_torch(env.m.actuator_gainprm)[:, :, 0]
        self.biases = wp.to_torch(env.m.actuator_biasprm)[:, :, :3]
        self.limits = wp.to_torch(env.m.actuator_forcerange)
        actuator = env.sim.get("actuator", {})
        self.backlash = math.radians(actuator.get("backlash_deg", 0.))
        self.delay = actuator.get("delay_steps", 0)
        self.pending = deque([self.packet()] * self.delay)
        self.engaged = self.command.clone()
        self.graph = None

    def packet(self):
        return tuple(t.clone() for t in (self.env.ctrl, self.gains, self.biases, self.limits))

    def install(self, packet):
        for dest, src in zip((self.env.ctrl, self.gains, self.biases, self.limits), packet):
            dest.copy_(src)

    def _advance(self):
        for _ in range(self.substeps):
            mjw.step(self.env.m, self.env.d)

    def step(self):
        requested = None
        if self.delay or self.backlash:
            requested = self.packet()
            self.pending.append(requested)
            pos, gain, bias, limits = self.pending.popleft()
            self.engaged = torch.where(gain != 0, self.engaged.clamp(pos-self.backlash, pos+self.backlash),
                                       self.engaged)
            self.install((torch.where(gain != 0, self.engaged, pos), gain, bias, limits))
        # First tick warms kernels (including implicit integration). Capture
        # records work without executing it, so launch once on the capture tick.
        if wp.get_device().is_cuda and self.ticks:
            if self.graph is None:
                with wp.ScopedCapture() as capture:
                    self._advance()
                self.graph = capture.graph
            wp.capture_launch(self.graph)
        else:
            self._advance()
        self.env.overflow |= wp.to_torch(self.env.d.overflow)
        if requested is not None:
            self.install(requested)
        self.ticks += 1
        if self.observe is not None:
            self.observe()

    def ik(self, xyz, pitch=0., roll=0.):
        env = self.env
        q = env.tensor([0., -.35, .85, 1.07, 1.52]).repeat(env.n, 1)
        best = q.clone()
        error = torch.full_like(q[:, 0], float("inf"))
        identity = torch.eye(5, device=q.device) * 1e-6
        extra = env.tensor([[0, .1, .1, .1, 0], [0, 0, 0, 0, .1]]).expand(env.n, -1, -1)
        kq = wp.to_torch(env.kin.qpos)
        site = wp.to_torch(env.kin.site_xpos)[:, env.site]
        for _ in range(32):
            kq[:, :5] = q
            mjw.kinematics(env.m, env.kin)
            mjw.com_pos(env.m, env.kin)
            r = torch.cat((xyz-site, (.1*(math.pi/2+pitch-q[:, 1:4].sum(1)))[:, None],
                           (.1*(1.5221+self.roll_bias+roll-q[:, 4]))[:, None]), 1)
            norm = torch.linalg.vector_norm(r, dim=1)
            improve = (error >= 2e-6) & (norm < error)
            best = torch.where(improve[:, None], q, best)
            error = torch.where(improve, norm, error)
            if q.device.type == "cpu" and torch.all(error < 2e-6):
                break
            j = torch.cat((env.jac(env.kin)[:, :, :5], extra), 1)
            jt = j.transpose(1, 2)
            solved = torch.linalg.solve_ex(j @ jt + identity, r.unsqueeze(-1)).result
            delta = (jt @ solved).squeeze(-1)
            q = (q + delta.clamp(-.3, .3)).clamp(env.limits[:, 0], env.limits[:, 1])
        return best

    def start(self, xyz, opening):
        self.command[:, :5] = self.ik(xyz)
        self.command[:, 5] = opening
        self.env.q[:, :6] = self.command
        self.env.ctrl.copy_(self.command)
        mjw.forward(self.env.m, self.env.d)
        self.engaged = self.command.clone()
        self.pending = deque([self.packet()] * self.delay)

    def effort(self, torque):
        self.limits[:, 5, 0] = -torque
        self.limits[:, 5, 1] = torque

    @contextmanager
    def arm_torque_mode(self, damping):
        gain, bias = self.gains[:, :4].clone(), self.biases[:, :4].clone()
        try:
            self.gains[:, :4] = 0
            self.biases[:, :4, 1] = 0
            self.biases[:, :4, 2] = -damping
            yield self.biases[:, :4, 0]
        finally:
            self.gains[:, :4] = gain
            self.biases[:, :4] = bias

    def move(self, seconds, xyz=None, opening=None, pitch=0.):
        end = self.command.clone()
        if xyz is not None:
            end[:, :5] = self.ik(xyz, pitch)
        if opening is not None:
            end[:, 5] = opening
        delta = end - self.command
        n = max(1, round(seconds / self.dt))
        for i in range(n):
            self.env.ctrl.copy_(self.command + jerk((i+1)/n)*delta)
            self.step()
        self.command = end


def grasp_site(env, pos):
    return pos + env.tensor([0., -(env.size[1]-.0031), .001])


def prepare_grasp(c, site, effort, baseline=0.):
    c.start(site+c.env.tensor([0., 0., .03]), 1.45)
    if baseline:
        c.move(baseline)
    c.move(.28, site)
    c.effort(effort)
    c.move(.28, opening=-.13)
    c.move(.12)


def push(c, pos, offset, distance, duration, velocity_drive=False):
    env = c.env
    is_round = env.spec["type"] == "cylinder"
    tall_sweep = velocity_drive and not is_round and env.size[2] > .065
    start = pos + env.tensor([-env.size[0]-.023, 0., .019-env.size[2]])
    start[:, 1] += offset
    if env.size[2] > .065:
        start[:, 2] -= .017
    opening = -.13
    if tall_sweep:
        opening = .19
        start[:, 1] -= .006
    if is_round:
        opening = .66 if velocity_drive else .47
        start[:, 1] -= (.020 if velocity_drive else .012) + offset
        start[:, 2] -= .013
    c.start(start, opening)
    c.move(.14)
    first = c.ticks
    ticks = max(1, round(duration/c.dt))
    hold = 0 if velocity_drive else max(1, round(.48/c.dt))
    speed = distance/duration * (2.2 if is_round else 1.)
    kp = env.tensor([60. if env.size[0] > .04 else 90., 650., 1400.])
    kd = env.tensor([13., 36., 48.])
    with c.arm_torque_mode(.22) as command:
        for i in range(ticks+hold):
            u = min((i+1)/ticks, 1.)
            goal = start.clone()
            goal[:, 0] += (distance+.012)*u
            if is_round:
                angle = torch.as_tensor(offset, device=pos.device) / .017 * (.38 if velocity_drive else .95) * u
                env.ctrl[:, 4] = c.command[:, 4] + angle
                goal[:, 0] += .027*(1-angle.cos()) - .012*angle.sin()
                goal[:, 1] += .012*(1-angle.cos()) + .027*angle.sin()
            if tall_sweep:
                goal[:, 2] += .004*u
            jac = env.jac(env.d)[:, :, :4]
            v = env.v[:, :4]
            velocity = mv(jac, v)
            force = (goal-env.site_pos)*kp - velocity*kd
            if velocity_drive:
                ramp = min((i+1)*c.dt/.45, 1.)
                force[:, 0] = (9. if tall_sweep else 8.)*(ramp*speed-velocity[:, 0])
            torque = mv(jac.transpose(1, 2), force) + env.bias[:, :4]
            if velocity_drive:
                torque += env.nominal_damping*v + env.nominal_frictionloss*(v/.04).tanh()
            torque[:, 1:4] += (5.*(math.pi/2-env.q[:, 1:4].sum(1))-.55*v[:, 1:4].sum(1))[:, None]
            command.copy_(torque)
            c.step()
    last = c.ticks
    c.command.copy_(env.q[:, :6])
    c.move(.36, start)
    c.move(.24)
    return first, last
