"""Hardware perturbations, packet timing and nominal trajectory compatibility."""
import mujoco as mj
import numpy as np
import pytest

from probing.gap.world import gap_config
from probing.sim.controller import Controller
from probing.sim.probes import run_probe
from probing.sim.scene import make_env
from probing.sim.sensors import Sensors
from probing.sim.tasks import run_task
from probing.types import PROBES, TASKS, Theta, load_config


def test_configs_and_physical_scaling():
    nominal, half, full, extra = (gap_config(level) for level in (0, .5, 1, 1.5))
    assert nominal == load_config() and full == load_config("reality_gap")
    assert {k: v for k, v in full.items() if k != "gap"} == nominal
    base = make_env("box", nominal).model
    for level, cfg, cone, delay in [
        (.5, half, mj.mjtCone.mjCONE_ELLIPTIC, 1),
        (1, full, mj.mjtCone.mjCONE_PYRAMIDAL, 1),
        (1.5, extra, mj.mjtCone.mjCONE_PYRAMIDAL, 2),
    ]:
        env = make_env("box", cfg)
        model = env.model
        assert model.opt.cone == cone
        assert Controller(env).delay == delay
        assert model.opt.impratio == pytest.approx(5*(4/5)**level)
        assert model.geom("shell").solref[0] == pytest.approx(.008*1.5**level)
        np.testing.assert_allclose(model.dof_damping[:6], base.dof_damping[:6]*1.22**level)
        np.testing.assert_allclose(model.dof_frictionloss[:6], base.dof_frictionloss[:6]*1.35**level)
        np.testing.assert_array_equal(model.dof_damping[6:], base.dof_damping[6:])
    with pytest.raises(ValueError):
        gap_config(-1.)


def test_seeded_nominal_and_neutral_path_bit_identical():
    nominal = gap_config(0.)
    neutral = {**nominal, "gap": {"actuator": {"delay_steps": 0, "backlash_deg": 0.},
                                  "sensing": {"load_scale": [1.]*6, "load_bias": [0.]*6}}}
    theta = Theta(.25, .6, .015, -.005, "bottle")
    for probe in PROBES:
        a, b = [run_probe(probe, theta, np.random.default_rng(9), cfg) for cfg in (nominal, neutral)]
        assert a.features.tobytes() == b.features.tobytes()
        assert a.seq.tobytes() == b.seq.tobytes()
        assert a.info == b.info
    for task in TASKS:
        a, b = [run_task(task, 35, theta, np.random.default_rng(9), cfg) for cfg in (nominal, neutral)]
        assert a == b


def test_delayed_mode_and_backlash_on_reversal(monkeypatch):
    env = make_env("box", gap_config())
    env.reset(np.random.default_rng(11))
    ctrl = Controller(env)
    ctrl.start(np.array([.22, 0., .08]), .7)
    seen = []
    def sample(model, data, nstep):
        seen.append((data.ctrl.copy(), model.actuator_gainprm[0, 0], model.actuator_biasprm[0, 0]))

    monkeypatch.setattr(mj, "mj_step", sample)
    initial = ctrl.command[0]
    old_gain = ctrl.m.actuator_gainprm[0, 0]
    for increment in (.1, .095, -.1):
        ctrl.d.ctrl[0] = initial + increment
        ctrl.step()
    assert [x[0][0] for x in seen] == pytest.approx(
        [initial, initial+.1-ctrl.backlash, initial+.1-ctrl.backlash])
    with ctrl.arm_torque_mode(.2) as torque:
        torque[0] = 1.5
        ctrl.step()
        ctrl.step()
    ctrl.step()
    ctrl.step()
    assert seen[3][0][0] == pytest.approx(initial-.1+ctrl.backlash)
    assert [x[1] for x in seen[3:]] == [old_gain, 0., 0., old_gain]
    assert seen[4][2] == 1.5


def test_load_calibration_before_filter_and_quantisation():
    cfg = gap_config()
    env = make_env("box", cfg)
    sensor = Sensors(env, cfg, np.random.default_rng(7), False)
    force = np.linspace(-.5, .5, 6)
    sensor.frames = [(np.zeros(6), force, np.zeros(3), 0.)] * 5
    seq, _, _ = sensor.readings()
    sensing = cfg["gap"]["sensing"]
    quant = cfg["sensors"]["load_quant"]
    expected = np.round((force*sensing["load_scale"] + sensing["load_bias"])/quant)*quant
    np.testing.assert_array_equal(seq[:, 6:], np.tile(expected, (5, 1)))


def test_gate_pairs_execution_noise_for_each_chosen_action(monkeypatch):
    from types import SimpleNamespace
    from scripts import gap_check

    draws = []
    def task(task, action, theta, rng, level):
        draw = rng.random()
        draws.append((task, action, draw))
        return SimpleNamespace(success=draw > level)

    def probe(name, theta, rng, level):
        return SimpleNamespace(features=np.array([rng.normal() + level]))

    monkeypatch.setattr(gap_check, "gap_config", lambda level: level)
    monkeypatch.setattr(gap_check, "run_task", task)
    monkeypatch.setattr(gap_check, "run_probe", probe)
    success, features = gap_check.evaluate((Theta(.25, .6, .01, 0.), [1, 3, 5], 93, 2))
    np.testing.assert_array_equal(success[0], np.ones(3))
    assert np.all(success[2:] == 0.)
    for i, level in enumerate(gap_check.LEVELS):
        assert draws[:6] == draws[6*i:6*i+6]
        np.testing.assert_allclose(np.array(features[i]) - np.array(features[0]), level)
    assert [entry[1] for entry in draws[:6]] == [1, 1, 3, 3, 5, 5]
