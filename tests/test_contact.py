import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from residual_arm import contact
from residual_arm.learned import DisturbanceObserver, LastLayer, OnlineSettings
from residual_arm.model import NOMINAL, TRUE_ARM, with_load
from residual_arm.payload import EstimatorSettings, LoadEstimator
from residual_arm.physics import Filter, FilterSettings
from residual_arm.simulate import simulate
from residual_arm.trajectory import random_trajectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

MOTION = random_trajectory(7, 3.0)
PUSH = contact.Push(2.0, 0.3, (25.0, 0.0, 10.0))


def run_of(arm, push=None):
    external = contact.Pushing(push) if push else None
    return simulate(DisturbanceObserver(40.0), MOTION, arm, 3, external=external)


@pytest.fixture(scope="module")
def pushed():
    return run_of(with_load(TRUE_ARM, 1.0), PUSH)


def test_push_changes_nothing_before_it_starts(pushed):
    free = run_of(with_load(TRUE_ARM, 1.0))
    start = round(PUSH.onset / 0.002)
    assert np.array_equal(free.q[: start + 1], pushed.q[: start + 1])
    assert np.abs(free.q[-1] - pushed.q[-1]).max() > 1e-6


def test_momentum_residual_is_the_external_torque_when_the_model_is_right():
    arm = replace(NOMINAL, delay_steps=contact.DELAY)
    free, hit = run_of(arm), run_of(arm, PUSH)
    prepare = contact.Preparer()
    z = np.stack([prepare.momentum_input(r.q, r.qd, r.torque) for r in (free, hit)])
    signal = contact.momentum_signal(z, 100.0)
    times = contact.sample_steps(len(MOTION)) * 0.002
    assert np.abs(signal[0]).max() < 0.5
    assert np.abs(signal[1][(times > 2.1) & (times < 2.25)]).max() > 3.0


def test_nothing_uses_the_future(pushed):
    prepare = contact.Preparer()
    cut = 800
    short = replace(pushed, **{k: v[:cut] for k, v in vars(pushed).items()})
    full, part = prepare(pushed), prepare(short)
    n = len(contact.sample_steps(cut))
    for key in full:
        rows = cut - 1 if key == "z" else n
        assert np.array_equal(full[key][:rows], part[key][:rows]), key
    a, b = (
        contact.load_signal(d["missing16"][None], d["phi16"][None], 16, 0.5, 1.0)
        for d in (full, part)
    )
    np.testing.assert_allclose(a[0, :n], b[0], rtol=1e-6)


def test_batched_estimators_match_the_controller_classes(pushed):
    data = contact.Preparer()(pushed)
    window, step = 16, 16 // contact.STRIDE
    missing, phi, x = (data[f"{k}{window}"].astype(float) for k in ("missing", "phi", "x"))
    estimator = LoadEstimator(EstimatorSettings(window, 0.5, 1.0, 2.0, 0.05))
    settings = FilterSettings(window, 1.0, 1.0, 0.05, 3.0)
    kalman = Filter(settings, False)
    ends = contact.sample_steps(len(MOTION))
    blocks = range(0, len(ends), step)
    for j in blocks:
        q, qd, qdd = x[j, :7], x[j, 7:14], x[j, 14:]
        torque = missing[j] + estimator.dynamics.inverse(q, qd, qdd)
        estimator.update(q, qd, qdd, torque)
        kalman.update(np.hstack([phi[j], np.eye(7)]), missing[j])
    # The sample one window after the last block is judged by the final estimate.
    last = blocks[-1] + step
    pad = [
        np.concatenate([a, np.repeat(a[-1:], last + 1 - len(a), axis=0)]) for a in (missing, phi)
    ]
    load = contact.load_signal(pad[0][None], pad[1][None], window, 0.5, 1.0)[0, last]
    theta = np.concatenate([[estimator.mass], estimator.mass * estimator.com])
    np.testing.assert_allclose(load, pad[0][last] - pad[1][last][:, :4] @ theta, atol=1e-2)
    both = contact.filter_signal(pad[0][None], pad[1][None], window, settings)[0, last]
    expected = pad[0][last] - pad[1][last] @ kalman.mean[:10] - kalman.mean[10:]
    np.testing.assert_allclose(both, expected, atol=1e-4)


def test_alarms_and_delays():
    values = np.zeros((2, 100))
    values[0, [10, 12, 60]] = 5.0, 4.0, 3.0
    values[1, 50] = 2.0
    assert list(contact.alarm_peaks(values, 20, 3)) == [5.0, 3.0, 2.0]
    ends = np.arange(100) * 50  # one sample every 0.1 s
    pushes = [contact.Push(5.5, 1.0, (1, 0, 0)), contact.Push(1.0, 0.5, (1, 0, 0))]
    delays = contact.detections(values, 1.0, ends, pushes)
    assert delays[0] == pytest.approx(0.5)
    assert np.isnan(delays[1])


def test_baseline_removes_a_constant_load():
    signal = np.ones((1, 50, 7)) * 3.0
    assert np.abs(contact.remove_baseline(signal, 0.1, 5)).max() < 1e-12
    assert contact.remove_baseline(signal, None, 5) is signal


def test_online_signal_matches_the_last_layer_class():
    rng = np.random.default_rng(0)
    features, missing = rng.standard_normal((41, 5)), rng.standard_normal((41, 7))
    start, prior = rng.standard_normal((5, 7)), np.full(5, 0.3)
    mean, std = np.arange(7.0), np.full(7, 2.0)
    layer = LastLayer(start, OnlineSettings(16, 0.1, 0.3), prior)
    for j in range(0, 40, 4):
        layer.update(features[j], (missing[j] - mean) / std)
    out = contact.online_signal(missing[None], features[None], mean, std, start, 16, 0.1, prior)[
        0, 40
    ]
    np.testing.assert_allclose(out, missing[40] - mean - std * (features[40] @ layer.weights))


def test_splits_share_no_motion_and_stay_away_from_training():
    import contact as study

    motions = {name: {seed for seed, _, _ in study.trials(name)} for name in study.SPLITS}
    development = motions["tune_push"] | motions["tune_free"] | motions["calibration"]
    assert not development & (motions["test_push"] | motions["test_free"])
    assert not motions["tune_push"] & motions["tune_free"]
    assert not motions["tune_free"] & motions["calibration"]
    assert max(set().union(*motions.values())) < 10000  # training motions start here


def test_reaction_leaves_everything_before_the_alarm_unchanged(pushed):
    import contact as study

    arm = with_load(TRUE_ARM, 1.0)
    push = contact.Pushing(PUSH)
    stopped = simulate(study.Reacting(1100, "stop"), MOTION, arm, 3, external=push)
    before = simulate(study.driver(), MOTION, arm, 3, external=push)
    assert np.array_equal(stopped.torque[:1100], before.torque[:1100])
    assert np.abs(stopped.torque[1100] - before.torque[1100]).max() > 0.1
