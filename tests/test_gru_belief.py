"""Raw history, posterior projection, checkpoint and evaluation regressions."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from probing.belief.gru_ensemble import GRUBelief, GRUEnsemble, mixture_logpdf
from probing.belief.seq_synthetic import HistoryDataset, synthetic_histories, synthetic_probe_seq
from probing.types import PROBES, SEQ_LEN, SEQ_CHANNELS, ProbeResult
from scripts.train_gru import evaluate, plot_metrics, split_objects


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_synthetic_shapes_and_physics():
    theta = np.array([.4, .6, .02, -.01])
    for probe in PROBES:
        seq = synthetic_probe_seq(probe, theta, np.random.default_rng(0))
        assert seq.shape == (SEQ_LEN, SEQ_CHANNELS)
        np.testing.assert_equal(seq, synthetic_probe_seq(probe, theta, np.random.default_rng(0)))
        assert np.isfinite(seq).all()
    light = theta.copy()
    light[0] = .06
    for probe, channel, sign in [("small_lift", 7, 1), ("centre_push", 1, -1)]:
        heavy_seq, light_seq = [synthetic_probe_seq(probe, obj, np.random.default_rng(9))
                                for obj in (theta, light)]
        assert sign * (heavy_seq - light_seq)[24:40, channel].mean() > .05
    data = synthetic_histories(128, np.random.default_rng(18))
    assert set((data.probes >= 0).sum(1)) == set(range(5))


def test_train_roundtrip_and_prefix_scores(tmp_path):
    rng = np.random.default_rng(3)
    data = synthetic_histories(100, rng)
    rows = np.repeat(np.arange(len(data.theta)), 2)
    path = tmp_path / "recorded.npz"
    np.savez(path, theta=data.theta[rows], seq=data.seq[rows], probes=data.probes[rows])
    train, test = split_objects(HistoryDataset.load(path), rng)
    assert set(map(tuple, train.theta)).isdisjoint(map(tuple, test.theta))
    model = GRUEnsemble(hidden=12, device="cpu")
    model.fit(train, epochs=1)
    path = tmp_path / "ensemble.pt"
    model.save(path)
    loaded = GRUEnsemble.load(path, device="cpu")
    seq = synthetic_probe_seq("tilt", train.theta[0], rng)
    result = ProbeResult("tilt", np.array([np.nan]), seq, 1.)
    for history in ([], [result], [result] * 4):
        mu, sd = model.member_predictions(history)
        mean, std = model.predict(history)
        assert mu.shape == sd.shape == (5, 4)
        assert np.all(sd > 0)
        assert np.any(mu[0] != mu[1])
        np.testing.assert_allclose(mean, mu.mean(0))
        np.testing.assert_allclose(std**2, (sd**2).mean(0) + mu.var(0), rtol=1e-6)
        assert model.hidden_states(history).shape == (5, 1 + len(history), 12)
        np.testing.assert_array_equal(loaded.predict(history), (mean, std))
    metrics = evaluate(loaded, train, test)
    assert metrics[0]["count"] == len(test.theta)
    for k, row in metrics.items():
        assert np.isfinite(row["joint_nll"])
        assert np.shape(row["ridge_r2"]) == (4,)
        assert row["count"] == ((test.probes >= 0).sum(1) >= k).sum()
    plot_metrics(metrics, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 3


def test_belief_concentrates_on_heavy_object():
    rng = np.random.default_rng(7)
    train = synthetic_histories(800, rng)
    model = GRUEnsemble(n_members=2, hidden=32, seed=23, device="cpu")
    model.fit(train, epochs=10, batch_size=80)
    theta = np.zeros((101, 4))
    theta[:, 0] = np.linspace(.05, .45, len(theta))
    theta[:, 1] = .6
    belief = GRUBelief(SimpleNamespace(theta=theta), model)
    prior = belief.copy()
    for probe in ("small_lift", "tilt"):
        seq = synthetic_probe_seq(probe, theta[-10], rng)
        belief.update(probe, ProbeResult(probe, np.empty(0), seq, 1.))
    mu, sd = model.member_predictions(belief.history)
    logw = mixture_logpdf(theta, mu[:, None], sd[:, None])
    expected = np.exp(logw - logw.max())
    np.testing.assert_allclose(belief.weights, expected / expected.sum())
    assert belief.weights.sum() == pytest.approx(1.)
    assert belief.mean()[0] > .33
    assert belief.weights[-35:].sum() > .7
    assert belief.ess() < prior.ess()
    assert belief.entropy() < prior.entropy()
    assert prior.history == []
