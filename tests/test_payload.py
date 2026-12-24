import json
from pathlib import Path

import numpy as np
import pytest

from residual_arm.controllers import AdaptiveComputedTorque, ComputedTorque
from residual_arm.model import NJ, NOMINAL, Q_HOME, TRUE_ARM, Dynamics, with_load
from residual_arm.payload import EstimatorSettings, Regressor
from residual_arm.simulate import metrics, simulate
from residual_arm.trajectory import random_trajectory

MOTION = random_trajectory(1000, duration=6.0)
TUNED = Path(__file__).resolve().parents[1] / "results" / "settings.json"


@pytest.mark.parametrize("com, tolerance", [((0, 0, 0), 1e-9), ((0.02, -0.03, 0.05), 0.15)])
def test_regressor_gives_the_torque_of_the_load(com, tolerance):
    mass = 2.0
    rng = np.random.default_rng(0)
    empty, loaded = Dynamics(), Dynamics(with_load(NOMINAL, mass, com))
    regressor = Regressor(empty)
    theta = mass * np.array([1.0, *com])
    for _ in range(20):
        q = Q_HOME + rng.uniform(-0.5, 0.5, NJ)
        qd, qdd = rng.uniform(-2, 2, NJ), rng.uniform(-5, 5, NJ)
        difference = loaded.inverse(q, qd, qdd) - empty.inverse(q, qd, qdd)
        predicted = regressor(qd, qdd) @ theta
        # The tolerance with an offset covers the quadratic term that is left out.
        np.testing.assert_allclose(predicted, difference, atol=tolerance)


def test_estimation_finds_a_known_load():
    mass, com = 2.0, (0.03, -0.02, 0.04)
    controller = AdaptiveComputedTorque(20.0)
    simulate(controller, MOTION, with_load(NOMINAL, mass, com))
    assert controller.estimator.mass == pytest.approx(mass, abs=0.05)
    np.testing.assert_allclose(controller.estimator.com, com, atol=0.01)


def test_estimation_stays_near_zero_without_a_load():
    controller = AdaptiveComputedTorque(20.0)
    simulate(controller, MOTION, NOMINAL)
    assert controller.estimator.mass < 0.05


def test_estimation_improves_tracking_with_a_load():
    arm = with_load(TRUE_ARM, 3.0, (0.02, 0.02, 0.03))
    plain = metrics(simulate(ComputedTorque(20.0), MOTION, arm), MOTION)
    adaptive = metrics(simulate(AdaptiveComputedTorque(20.0), MOTION, arm), MOTION)
    assert adaptive["hand_rms_mm"] < 0.6 * plain["hand_rms_mm"]


def test_tuned_settings_find_the_mass_of_a_known_load():
    chosen = json.loads(TUNED.read_text())
    settings = EstimatorSettings(**chosen["estimator"])
    controller = AdaptiveComputedTorque(chosen["bandwidth"], settings)
    simulate(controller, MOTION, with_load(NOMINAL, 2.0, (0.03, -0.02, 0.04)))
    # The short memory chosen for tracking recovers the mass but not the centre of mass.
    assert controller.estimator.mass == pytest.approx(2.0, abs=0.1)
