"""Control-clock telemetry with independent host sensor RNGs for each object."""
import mujoco_warp as mjw
import numpy as np
from scipy.signal import lfilter
import torch
import warp as wp

from probing.types import SEQ_LEN
from probing.sim.sensors import Sensors as ReferenceSensors


class Sensors:
    def __init__(self, env, cfg, noise, capacity=0):
        self.env, self.noise = env, noise
        # Calibration setup is pure and identical to the single-world recorder.
        self.cfg = ReferenceSensors(env, cfg, env.rngs[0], noise).cfg
        self.frames = torch.empty((env.n, capacity, 16), dtype=torch.float32, device=env.device)
        self.count = 0

    def estimate(self):
        pos = self.env.pos.clone()
        if self.noise:
            sigma = self.cfg["obj_pos_noise_std"]/5
            pos += self.env.tensor([rng.normal(0, sigma, 3) for rng in self.env.rngs])
        return pos

    def sample(self):
        frame = self.frames[:, self.count]
        env = self.env
        frame[:, :6] = env.q[:, :6]
        frame[:, 6:12] = env.force
        frame[:, 12:15] = env.pos
        frame[:, 15] = torch.atan2(env.rot[:, 1, 0], env.rot[:, 0, 0])
        self.count += 1

    def readings(self):
        frames = self.frames[:, :self.count].cpu().numpy().astype(float)
        q, load, pos, yaw = frames[:, :, :6], frames[:, :, 6:12], frames[:, :, 12:15], frames[:, :, 15]
        c = self.cfg
        tick = 2*np.pi/c["joint_pos_ticks_per_rev"]
        q = np.round(q/tick)*tick
        load = c["load_scale"]*load+c["load_bias"]
        alpha = c["load_lowpass_alpha"]
        load, _ = lfilter([alpha], [1, alpha-1], load, axis=1, zi=(1-alpha)*load[:, :1])
        load = np.round(load/c["load_quant"])*c["load_quant"]
        if self.noise:
            for arr, key in ((q, "joint_pos"), (load, "load"), (pos, "obj_pos"), (yaw, "obj_yaw")):
                for world, rng in zip(arr, self.env.rngs):
                    world += rng.normal(0, c[key+"_noise_std"], world.shape)
        return np.concatenate((q, load), axis=2), pos, yaw

    def relative(self, q, pos):
        env = self.env
        wp.to_torch(env.kin.qpos)[:, :6] = env.tensor(q)
        mjw.kinematics(env.m, env.kin)
        return pos - wp.to_torch(env.kin.site_xpos)[:, env.site].cpu().numpy()


def resample(seq: np.ndarray) -> np.ndarray:
    """Linear interpolation over the tick axis for every world and channel."""
    at = np.linspace(0, seq.shape[1]-1, SEQ_LEN)
    lo, hi = np.floor(at).astype(int), np.ceil(at).astype(int)
    return seq[:, lo] + (at-lo)[:, None]*(seq[:, hi]-seq[:, lo])
