import numpy as np

from residual_arm.delay import DelayedComputedTorque, DelayedLoadEstimation, DelayedObserver
from residual_arm.learned import OnlineSettings
from residual_arm.mixture import Mixture, MixtureSettings
from residual_arm.model import NOMINAL, TRUE_ARM, with_load
from residual_arm.payload import EstimatorSettings
from residual_arm.simulate import simulate
from residual_arm.trajectory import random_trajectory

DELAY = TRUE_ARM.delay_steps


def experts():
    return [
        DelayedComputedTorque(40.0, 0),
        DelayedLoadEstimation(40.0, EstimatorSettings(10, 0.2, 0.3, 2.0, 0.05, 0)),
        DelayedObserver(40.0, DELAY, OnlineSettings(10, 0.03, 1e-3)),
    ]


def test_one_expert_gives_the_controller_itself():
    trajectory = random_trajectory(1, 1.0)
    arm = with_load(TRUE_ARM, 1.0)
    for alone, expert in zip(experts(), experts(), strict=True):
        single = simulate(alone, trajectory, arm, 1)
        mixed = simulate(Mixture([expert], DELAY), trajectory, arm, 1)
        np.testing.assert_allclose(mixed.q, single.q, atol=1e-12)


def test_the_weight_goes_to_the_expert_whose_model_is_right():
    """Without a load and friction the plain model is exact; with a load it is the worst."""
    trajectory = random_trajectory(2, 2.0)
    mixture = Mixture(experts(), 0, MixtureSettings(memory=0.2, scale=0.05))
    simulate(mixture, trajectory, NOMINAL, 2)
    assert mixture.mean_weights[0] > 0.3
    simulate(mixture, trajectory, with_load(TRUE_ARM, 2.0), 2)
    assert mixture.mean_weights[0] < 0.1
    np.testing.assert_allclose(mixture.mean_weights.sum(), 1.0)


def test_large_scale_gives_equal_weights():
    mixture = Mixture(experts(), DELAY, MixtureSettings(scale=1e9))
    simulate(mixture, random_trajectory(3, 1.0), with_load(TRUE_ARM, 2.0), 3)
    np.testing.assert_allclose(mixture.mean_weights, 1 / 3, rtol=1e-6)


def test_no_expert_is_judged_with_later_knowledge():
    """The torque of a measurement is predicted from what was known one measurement earlier."""
    mixture = Mixture(experts(), DELAY)
    used, judge = [], mixture.judge

    def spy(measurement):
        used.append((mixture.known[2].copy(), mixture.experts[2].estimate().copy()))
        judge(measurement)

    mixture.judge = spy
    simulate(mixture, random_trajectory(4, 0.5), with_load(TRUE_ARM, 1.0), 4)
    assert len(used) > 10
    np.testing.assert_array_equal(used[0][0], 0.0)
    for known, now in used:
        np.testing.assert_array_equal(known, now)  # the expert learns after the judgement
