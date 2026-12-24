import numpy as np
import pytest

from residual_arm.model import DT, NJ, VELOCITY_LIMIT, build_model
from residual_arm.trajectory import hand_path, hand_positions, random_trajectory


def check(trajectory):
    model = build_model()
    assert np.all(trajectory.q > model.jnt_range[:, 0])
    assert np.all(trajectory.q < model.jnt_range[:, 1])
    assert np.all(np.abs(trajectory.qd) < VELOCITY_LIMIT)
    assert np.allclose(trajectory.qd[0], 0, atol=1e-3)
    # The derivatives agree with finite differences.
    qd = (trajectory.q[2:] - trajectory.q[:-2]) / (2 * DT)
    qdd = (trajectory.qd[2:] - trajectory.qd[:-2]) / (2 * DT)
    np.testing.assert_allclose(qd, trajectory.qd[1:-1], atol=2e-3)
    np.testing.assert_allclose(qdd, trajectory.qdd[1:-1], atol=2e-2)


def test_random_motions_are_smooth_and_within_limits():
    for seed in range(20):
        check(random_trajectory(seed, duration=10.0))


def test_faster_motions_are_faster():
    slow, fast = random_trajectory(3), random_trajectory(3, speed=1.6)
    assert np.abs(fast.qd).mean() > 1.3 * np.abs(slow.qd).mean()
    assert np.all(np.abs(fast.qd) < 2 * VELOCITY_LIMIT)


def test_the_seed_fixes_the_motion():
    np.testing.assert_array_equal(random_trajectory(5).q, random_trajectory(5).q)
    assert np.abs(random_trajectory(5).q - random_trajectory(6).q).max() > 0.1


@pytest.mark.parametrize("shape", ["circle", "eight"])
def test_hand_paths(shape):
    trajectory = hand_path(shape, duration=5.0)
    assert trajectory.q.shape == (2500, NJ)
    check(trajectory)
    hand = hand_positions(trajectory.q)
    extent = np.ptp(hand, axis=0)
    if shape == "circle":
        np.testing.assert_allclose(extent, [0.24, 0.24, 0.0], atol=1e-3)
    else:
        np.testing.assert_allclose(extent, [0.0, 0.24, 0.12], atol=1e-3)
