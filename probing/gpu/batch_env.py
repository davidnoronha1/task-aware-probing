"""One MuJoCo Warp world batch with independently calibrated rigid objects."""
from contextlib import contextmanager

import mujoco as mj
import mujoco_warp as mjw
from mujoco_warp._src.support import jac
import numpy as np
import torch
import warp as wp

from probing.sim.scene import dimensions, inertial, scene_xml
from probing.types import Theta


# Accuracy limits (CPU MuJoCo also just stops at these) are counted per world; capacity
# overflows (contacts, constraints, broad/narrow phase, CCD) stay fatal.
_SOFT = {name.lower(): int(getattr(mjw.OverflowType, name))
         for name in ("EPA_HORIZON", "ITERATIONS", "LS_ITERATIONS")}
_SOFT_MASK = sum(_SOFT.values())
# Running totals of simulated worlds and of worlds that hit each soft limit.
EPA_STATS = {"worlds": 0, **dict.fromkeys(_SOFT, 0)}


@contextmanager
def device_scope(backend: str):
    """Run Warp and torch on the same device and CUDA stream."""
    device = wp.get_device("cpu" if backend == "warp_cpu" else "cuda:0")
    with wp.ScopedDevice(device):
        if not device.is_cuda:
            yield
            return
        # Warp releases solver temporaries on the legacy default stream.
        # Its blocking stream orders those frees and supports graph capture.
        stream = wp.get_stream(device)
        if not stream.cuda_stream or not stream.is_blocking:
            stream = wp.Stream(device)
        with wp.ScopedStream(stream), torch.cuda.stream(wp.stream_to_torch(stream)):
            yield


class BatchEnv:
    """One mutable physics workspace for a batch with a shared shell geometry."""

    def __init__(self, shape: str, thetas: np.ndarray, seeds: np.ndarray, cfg: dict,
                 noise: bool, *, drive: bool = False):
        self.n = len(thetas)
        self.rngs = [np.random.default_rng(int(seed)) for seed in seeds]
        self.spec = {**cfg.get("heldout_shapes", {}), **cfg["shapes"]}[shape]
        self.size = dimensions(self.spec)
        self.sim = cfg["sim"]
        if "gap" in cfg:
            gap = cfg["gap"]
            self.sim = {**self.sim, **gap.get("contact", {}), "actuator": gap.get("actuator", {})}
        theta = Theta(max(.2, self.spec["shell_mass"]), .6, 0., 0., shape)
        host = mj.MjModel.from_xml_string(scene_xml(self.spec, self.sim, theta))
        self.obj = host.body("object").id
        self.hand = host.body("gripper").id
        self.site = host.site("gripperframe").id
        self.device = wp.device_to_torch(wp.get_device())
        self.limits = self.tensor(host.jnt_range[:5])
        self.nominal_damping = self.tensor(host.dof_damping[:4])
        self.nominal_frictionloss = self.tensor(host.dof_frictionloss[:4])
        actuator = self.sim.get("actuator", {})
        host.dof_damping[:6] *= actuator.get("damping_scale", 1.)
        host.dof_frictionloss[:6] *= actuator.get("frictionloss_scale", 1.)
        # Priority has no world axis in Warp. Every member of this single-shape
        # task batch uses the same pad surface. Probes get their own model.
        if drive and (self.spec["type"] == "cylinder" or self.size[2] > .065):
            for name in ("fixed_pad", "moving_pad"):
                host.geom(name).priority[:] = 2
                host.geom(name).friction[0] = .24 if self.spec["type"] == "cylinder" else .16
        host.actuator_forcerange[5] = [-3.35, 3.35]
        scratch = mj.MjData(host)
        # mj_setConst recomputes the reference inertias used by the contact
        # solver, including both inverse weights and subtree masses.
        fields = ("body_mass", "body_ipos", "body_iquat", "body_inertia", "body_invweight0",
                  "body_subtreemass", "dof_invweight0", "geom_friction")
        modes = ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
        self.m = mjw.put_model(host, batch_sizes=dict.fromkeys(fields + modes, self.n))
        arrays = {k: np.empty((self.n, *getattr(host, k).shape), dtype=np.float32) for k in fields}
        for i, row in enumerate(thetas):
            theta = Theta.from_vec(row, shape)
            host.body_ipos[self.obj], host.body_inertia[self.obj], host.body_iquat[self.obj] = inertial(self.spec, theta)
            host.body_mass[self.obj] = theta.mass
            host.geom("shell").friction[0] = theta.friction
            mj.mj_setConst(host, scratch)
            for name in fields:
                arrays[name][i] = getattr(host, name)
        for name, values in arrays.items():
            getattr(self.m, name).assign(values)
        mj.mj_resetData(host, scratch)
        mj.mj_forward(host, scratch)
        self.d = mjw.put_data(host, scratch, nworld=self.n, nconmax=24, nccdmax=8, njmax=96)
        self.kin = mjw.make_data(host, nworld=self.n, nconmax=1, nccdmax=1, njmax=1)
        self.q = wp.to_torch(self.d.qpos)
        self.v = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.site_pos = wp.to_torch(self.d.site_xpos)[:, self.site]
        self.pos = wp.to_torch(self.d.xpos)[:, self.obj]
        self.rot = wp.to_torch(self.d.xmat)[:, self.obj]
        self.bias = wp.to_torch(self.d.qfrc_bias)
        self.force = wp.to_torch(self.d.actuator_force)
        self.jacobian = wp.empty((self.n, 3, host.nv), dtype=float)
        self.bodies = wp.full(self.n, int(host.site_bodyid[self.site]), dtype=int)
        if noise:
            self.q[:, 6:8] += self.tensor([rng.normal(0, .0006, 2) for rng in self.rngs])
        mjw.forward(self.m, self.d)
        self.overflow = wp.to_torch(self.d.overflow).clone()

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=self.device)

    def jac(self, data):
        """World-frame point Jacobian at the tool site."""
        pos = wp.to_torch(data.site_xpos)[:, self.site].contiguous()
        points = wp.from_torch(pos, dtype=wp.vec3)
        jac(self.m, data, self.jacobian, None, points, self.bodies)
        return wp.to_torch(self.jacobian)

    def check(self) -> None:
        """Reject rollouts that exceeded a solver or contact capacity.

        EPA horizon and (line-search) iteration limits only make one step of one world
        less accurate, as on the CPU, so they are counted, not fatal.
        """
        contacts = int(self.d.nacon.numpy()[0])
        flags = self.overflow.cpu().numpy()
        EPA_STATS["worlds"] += self.n
        for name, bit in _SOFT.items():
            EPA_STATS[name] += int(((flags & bit) != 0).sum())
        flags = flags & ~_SOFT_MASK
        if contacts > self.d.naconmax or flags.any():
            raise RuntimeError(f"MuJoCo Warp overflow: {contacts}/{self.d.naconmax} contacts, "
                               f"world flags {np.unique(flags).tolist()}")
