import numpy as np
import pytest

from residual_arm.controllers import ComputedTorque
from residual_arm.data import STRIDE, WINDOW, collect, samples
from residual_arm.learned import (
    DisturbanceObserver,
    GatedResidualController,
    LastLayer,
    OnlineResidualController,
    OnlineSettings,
    ResidualController,
    gate,
)
from residual_arm.measure import Window, average
from residual_arm.model import DT, NOMINAL, TRUE_ARM, with_load
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import random_trajectory

ARM = with_load(TRUE_ARM, 1.0)
SMALL = NetworkSettings(width=32, weight_decay=1e-3, steps=600)


@pytest.fixture(scope="module")
def ensemble():
    motions = [(random_trajectory(seed, 5.0), ARM, seed) for seed in range(10000, 10006)]
    return Ensemble(*collect(ComputedTorque(20.0), motions), SMALL)


def test_the_window_matches_the_offline_average():
    rng = np.random.default_rng(0)
    q, qd, torque = rng.standard_normal((3, 11, 7))
    window = Window(10)
    results = [window.add(q[k], qd[k], torque[k]) for k in range(11)]
    assert all(r is None for r in results[:10])
    for got, wanted in zip(results[10], average(q, qd, torque[:10]), strict=True):
        np.testing.assert_allclose(got, wanted)
    np.testing.assert_allclose(results[10][2], (qd[10] - qd[0]) / (10 * DT))


def test_the_residual_is_near_zero_when_the_model_is_right():
    run = simulate(ComputedTorque(20.0), random_trajectory(1000, 4.0), NOMINAL)
    inputs, targets = samples(run)
    assert inputs.shape == (len(range(0, len(run.q) - WINDOW, STRIDE)), 21)
    assert np.sqrt(np.mean(targets**2)) < 0.05


def test_the_network_learns_a_smooth_function():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (512, 3))
    y = np.stack([np.sin(2 * x[:, 0]), x[:, 1] * x[:, 2]], axis=1)
    model = Ensemble(x, y, NetworkSettings(width=32, weight_decay=0.0, steps=1500), members=3)
    mean, near = model.predict(x[:100])
    assert np.sqrt(np.mean((mean - y[:100]) ** 2)) < 0.05
    far = model.predict(x[:100] * 4)[1]
    assert far.mean() > 5 * near.mean()


def test_features_and_last_layer_give_the_member_prediction(ensemble):
    x = np.arange(21) / 21
    direct = ensemble.member(x[None], 1)[0]
    rebuilt = ensemble.y_mean + ensemble.y_std * (ensemble.features(x, 1) @ ensemble.last_layer(1))
    np.testing.assert_allclose(rebuilt, direct)


def test_the_mean_for_one_input_matches_the_prediction(ensemble):
    x = np.arange(21) / 21
    np.testing.assert_allclose(ensemble.mean(x), ensemble.predict(x)[0][0])


def test_training_repeats_with_the_seed():
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((2, 64, 4))
    settings = NetworkSettings(width=8, steps=20)
    np.testing.assert_array_equal(
        Ensemble(x, y, settings).predict(x)[0], Ensemble(x, y, settings).predict(x)[0]
    )


def test_the_residual_improves_tracking_of_the_trained_load(ensemble):
    motion = random_trajectory(1000, 5.0)
    plain = metrics(simulate(ComputedTorque(20.0), motion, ARM), motion)
    learned = metrics(simulate(ResidualController(20.0, ensemble), motion, ARM), motion)
    assert learned["hand_rms_mm"] < 0.6 * plain["hand_rms_mm"]


def test_the_gate_opens_and_closes(ensemble):
    assert gate(0.0, 1.0) == 1.0
    assert gate(10.0, 1.0) < 1e-6
    motion = random_trajectory(1000, 2.0)
    run = {}
    for name, controller in [
        ("plain", ComputedTorque(20.0)),
        ("residual", ResidualController(20.0, ensemble)),
        ("open", GatedResidualController(20.0, ensemble, 1e9)),
        ("closed", GatedResidualController(20.0, ensemble, 1e-9)),
    ]:
        run[name] = simulate(controller, motion, ARM).torque
    np.testing.assert_allclose(run["open"], run["residual"])
    np.testing.assert_allclose(run["closed"], run["plain"])


def test_last_layer_regression_finds_known_weights_and_keeps_the_prior():
    rng = np.random.default_rng(0)
    start, true = rng.standard_normal((2, 4, 2))
    regression = LastLayer(start, OnlineSettings(memory=1e9, prior=1e-6))
    np.testing.assert_allclose(regression.weights, start)
    for _ in range(50):
        features = rng.standard_normal(4)
        regression.update(features, features @ true)
    np.testing.assert_allclose(regression.weights, true, atol=1e-5)
    stiff = LastLayer(start, OnlineSettings(prior=1e9))
    stiff.update(np.ones(4), np.ones(2))
    np.testing.assert_allclose(stiff.weights, start, atol=1e-6)


def test_online_updates_adapt_to_a_load_that_was_not_trained(ensemble):
    arm, motion = with_load(TRUE_ARM, 3.0), random_trajectory(1000, 5.0)
    fixed = metrics(simulate(ResidualController(20.0, ensemble), motion, arm), motion)
    online = OnlineResidualController(20.0, ensemble)
    first = simulate(online, motion, arm)
    assert metrics(first, motion)["hand_rms_mm"] < 0.7 * fixed["hand_rms_mm"]
    # A second run starts again from the trained weights.
    np.testing.assert_array_equal(simulate(online, motion, arm).q, first.q)


def test_observer_lowers_the_error_with_an_unknown_load():
    motion = random_trajectory(0, 3.0)
    arm = with_load(TRUE_ARM, 2.0)
    errors = [
        metrics(simulate(c, motion, arm), motion)["hand_rms_mm"]
        for c in (ComputedTorque(40), DisturbanceObserver(40, OnlineSettings(memory=0.02)))
    ]
    assert errors[1] < 0.5 * errors[0]
