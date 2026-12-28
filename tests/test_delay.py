from dataclasses import replace

import numpy as np
import pytest

from residual_arm.controllers import AdaptiveComputedTorque, ComputedTorque
from residual_arm.data import samples
from residual_arm.delay import (
    DelayedComputedTorque,
    DelayedLoadEstimation,
    DelayedObserver,
    DelayedOnline,
)
from residual_arm.learned import (
    DisturbanceObserver,
    OnlineResidualController,
    OnlineSettings,
    ResidualController,
)
from residual_arm.measure import Window
from residual_arm.model import NOMINAL, TRUE_ARM, with_load
from residual_arm.network import Ensemble, NetworkSettings
from residual_arm.payload import EstimatorSettings
from residual_arm.simulate import Unstable, metrics, simulate
from residual_arm.trajectory import random_trajectory

MOTION = random_trajectory(1000, 3.0)
ARM = with_load(TRUE_ARM, 1.5, (0.02, 0.0, 0.03))
FAST = OnlineSettings(memory=0.02, prior=1e-3)


@pytest.fixture(scope="module")
def ensemble():
    run = simulate(ComputedTorque(30.0), random_trajectory(10000, 10.0), ARM)
    return Ensemble(*samples(run), NetworkSettings(width=16, weight_decay=1.0, steps=100))


def test_without_a_delay_they_are_the_plain_controllers(ensemble):
    estimator = EstimatorSettings(memory=0.05)
    pairs = [
        (DelayedComputedTorque(40, 0), ComputedTorque(40)),
        (DelayedComputedTorque(40, 0, ensemble), ResidualController(40, ensemble)),
        (DelayedObserver(40, 0, FAST), DisturbanceObserver(40, FAST)),
        (DelayedOnline(40, 0, FAST, ensemble), OnlineResidualController(40, ensemble, FAST)),
        (DelayedLoadEstimation(40, estimator), AdaptiveComputedTorque(40, estimator)),
    ]
    for ours, plain in pairs:
        a, b = simulate(ours, MOTION, ARM), simulate(plain, MOTION, ARM)
        np.testing.assert_allclose(a.q, b.q, atol=1e-9)


def test_the_window_pairs_motion_with_the_torque_applied_after_the_delay():
    window = Window(4, lag=3)
    got = []
    for k in range(12):
        # The command of step k is applied at step k + 3, where the state is k + 3.
        measurement = window.add(np.full(7, float(k)), np.zeros(7), np.full(7, k + 3.0))
        if measurement is not None:
            got.append((measurement[0][0], measurement[3][0]))
    # Mean state over steps 3 to 7 against the torques applied at steps 3 to 6.
    assert got == [(5.0, 4.5), (9.0, 8.5)]


def test_samples_with_the_right_lag_have_no_missing_torque():
    arm = replace(NOMINAL, delay_steps=10)
    run = simulate(DelayedComputedTorque(20.0, 10), MOTION, arm)
    right, wrong = (np.sqrt(np.mean(samples(run, lag=lag)[1] ** 2)) for lag in (10, 0))
    assert right < 0.1 * wrong


def test_knowing_the_delay_lowers_the_error_with_the_right_model():
    arm = replace(NOMINAL, delay_steps=10)
    aware, plain = (
        metrics(simulate(DelayedComputedTorque(20.0, d), MOTION, arm), MOTION)["hand_rms_mm"]
        for d in (10, 0)
    )
    assert aware < 0.7 * plain


def test_the_observer_that_knows_the_delay_stays_stable_longer():
    arm = replace(ARM, delay_steps=10)
    aware = simulate(DelayedObserver(20.0, 10, FAST), MOTION, arm)
    plain = simulate(DelayedObserver(20.0, 0, FAST), MOTION, arm)
    assert metrics(aware, MOTION)["saturated"] == 0.0
    assert metrics(plain, MOTION)["saturated"] > 0.1


def test_the_combination_starts_again_at_every_motion(ensemble):
    controller = DelayedObserver(40, 2, FAST, ensemble)
    first = simulate(controller, MOTION, ARM)
    simulate(controller, random_trajectory(1001, 1.0), with_load(TRUE_ARM, 3.0))
    np.testing.assert_array_equal(simulate(controller, MOTION, ARM).q, first.q)


def test_losing_the_reference_is_reported():
    with pytest.raises(Unstable):
        simulate(ComputedTorque(150.0), MOTION, replace(ARM, delay_steps=30), max_error=0.05)
