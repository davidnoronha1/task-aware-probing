import numpy as np

from probing.sim.scene import make_env
from probing.sim.sensors import Sensors, resample
from probing.types import SEQ_LEN, load_config


def test_telemetry_scale_filter_and_encoder_resolution():
    cfg = load_config()
    cfg["sensors"].update(load_scale=2., load_bias=.1, load_lowpass_alpha=.5, load_quant=.01)
    env = make_env("box", cfg)
    rng = np.random.default_rng(37)
    env.reset(rng, noise=False)
    env.data.qpos[:6] = .041
    sensor = Sensors(env, cfg, rng, noise=False)
    for force in (0., 1., 1.):
        env.data.actuator_force[:] = force
        sensor.sample()
    seq, positions, yaw = sensor.readings()
    ticks = 2*np.pi / 4096
    np.testing.assert_allclose(seq[:, :6], round(.041/ticks)*ticks)
    np.testing.assert_allclose(seq[:, 6:], np.tile([.1, 1.1, 1.6], (6, 1)).T)
    assert positions.shape == (3, 3) and yaw.shape == (3,)
    raw = resample(seq)
    assert raw.shape == (SEQ_LEN, 12)
    np.testing.assert_array_equal(raw[[0, -1]], seq[[0, -1]])
