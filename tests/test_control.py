import numpy as np
import pytest

from residual_arm.controllers import ComputedTorque, PDGravity
from residual_arm.model import DT, NOMINAL, TORQUE_LIMIT, TRUE_ARM, with_load
from residual_arm.simulate import metrics, recovery_time, simulate
from residual_arm.trajectory import random_trajectory

MOTION = random_trajectory(1000, duration=4.0)


def track(controller, arm):
    return metrics(simulate(controller, MOTION, arm), MOTION)


def test_computed_torque_is_near_perfect_when_the_model_is_right():
    assert track(ComputedTorque(20.0), NOMINAL)["hand_max_mm"] < 0.5


def test_computed_torque_suffers_when_the_model_is_wrong():
    right = track(ComputedTorque(20.0), NOMINAL)["hand_rms_mm"]
    wrong = track(ComputedTorque(20.0), with_load(TRUE_ARM, 2.0))["hand_rms_mm"]
    assert wrong > 10 * right


def test_computed_torque_beats_pd_with_the_right_model():
    ct = track(ComputedTorque(20.0), NOMINAL)["hand_rms_mm"]
    pd = track(PDGravity(20.0), NOMINAL)["hand_rms_mm"]
    assert ct < 0.2 * pd


def test_torque_stays_within_limits_and_runs_repeat():
    arm = with_load(TRUE_ARM, 3.0)
    first = simulate(ComputedTorque(20.0), MOTION, arm, seed=1)
    again = simulate(ComputedTorque(20.0), MOTION, arm, seed=1)
    assert np.all(np.abs(first.torque) <= TORQUE_LIMIT)
    np.testing.assert_array_equal(first.q, again.q)


def test_the_load_can_change_during_a_motion():
    empty, loaded = TRUE_ARM, with_load(TRUE_ARM, 2.0)
    controller = ComputedTorque(20.0)
    plain = simulate(controller, MOTION, empty)
    picked_up = simulate(controller, MOTION, empty, change=(2.0, loaded))
    np.testing.assert_array_equal(plain.q[:1000], picked_up.q[:1000])
    assert np.abs(plain.q[1100:] - picked_up.q[1100:]).max() > 0.005


def test_recovery_time_of_a_decaying_error():
    reference = np.ones(2000)
    error = reference.copy()
    error[1000:1400] = 5.0
    assert recovery_time(error, reference, 1000, window=1) == pytest.approx(400 * DT)
    assert recovery_time(reference + 5.0, reference, 1000) is None
