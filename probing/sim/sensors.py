"""Servo telemetry and external camera observations sampled on the control clock."""
import mujoco as mj
import numpy as np
from scipy.signal import lfilter

from probing.types import SEQ_LEN
from .scene import Env


class Sensors:
    def __init__(self, env: Env, cfg: dict, rng: np.random.Generator, noise: bool):
        self.env, self.cfg, self.rng, self.noise = env, cfg["sensors"], rng, noise
        adjustment = cfg.get("gap", {}).get("sensing", {})
        if adjustment:
            self.cfg = self.cfg.copy()
            self.cfg["load_scale"] = self.cfg["load_scale"] * np.asarray(adjustment.get("load_scale", 1.))
            self.cfg["load_bias"] = self.cfg["load_bias"] + np.asarray(adjustment.get("load_bias", 0.))
            for key in ("joint_pos", "obj_pos", "obj_yaw"):
                self.cfg[key + "_noise_std"] *= adjustment.get(key + "_noise_scale", 1.)
        self.frames = []

    def estimate(self) -> np.ndarray:
        """Static pose estimate from a short average of 25 camera frames."""
        p = self.env.data.xpos[self.env.obj].copy()
        if self.noise:
            p += self.rng.normal(0., self.cfg["obj_pos_noise_std"] / 5, 3)
        return p

    def sample(self) -> None:
        d, i = self.env.data, self.env.obj
        mat = d.xmat[i]
        self.frames.append((d.qpos[:6].copy(), d.actuator_force.copy(), d.xpos[i].copy(),
                            np.arctan2(mat[3], mat[0])))

    def readings(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q, load, pos, yaw = map(np.asarray, zip(*self.frames))
        c = self.cfg
        ticks = 2*np.pi / c["joint_pos_ticks_per_rev"]
        q = np.round(q / ticks) * ticks
        load = c["load_scale"] * load + c["load_bias"]
        alpha = c["load_lowpass_alpha"]
        load, _ = lfilter([alpha], [1, alpha-1], load, axis=0, zi=(1-alpha)*load[:1])
        load = np.round(load / c["load_quant"]) * c["load_quant"]
        if self.noise:
            for arr, key in [(q, "joint_pos_noise_std"), (load, "load_noise_std"),
                             (pos, "obj_pos_noise_std"), (yaw, "obj_yaw_noise_std")]:
                arr += self.rng.normal(0., c[key], arr.shape)
        return np.column_stack((q, load)), pos, yaw

    def relative(self, q: np.ndarray, pos: np.ndarray) -> np.ndarray:
        """Camera position relative to fingertip FK from the encoders."""
        k = self.env.kin
        k.qpos[:6] = q
        mj.mj_kinematics(self.env.model, k)
        return pos - k.site_xpos[self.env.site]


def resample(seq: np.ndarray) -> np.ndarray:
    at = np.linspace(0, len(seq)-1, SEQ_LEN)
    return np.column_stack([np.interp(at, np.arange(len(seq)), col) for col in seq.T])
