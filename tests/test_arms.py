import mujoco
import numpy as np
import pytest

from residual_arm.arms import IIWA, PANDA
from residual_arm.controllers import ComputedTorque
from residual_arm.model import NJ, NOMINAL, Dynamics, build_model, with_load
from residual_arm.simulate import simulate
from residual_arm.trajectory import random_trajectory

ARMS = pytest.mark.parametrize("robot", [PANDA, IIWA], ids=lambda robot: robot.name)


def motion(robot, seed):
    return random_trajectory(
        seed,
        duration=3.0,
        center=robot.home,
        amplitude=robot.amplitude,
        velocity_limit=robot.velocity_limit,
    )


@ARMS
def test_gravity_torque_is_the_slope_of_the_potential_energy(robot):
    model = build_model(with_load(NOMINAL, 2.0), robot.xml)
    dynamics = Dynamics(with_load(NOMINAL, 2.0), robot.xml)
    data = mujoco.MjData(model)

    def energy(q):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return -np.sum(model.body_mass[:, None] * data.xipos * model.opt.gravity)

    rng = np.random.default_rng(0)
    for _ in range(5):
        q = robot.home + rng.uniform(-0.5, 0.5, NJ)
        step = 1e-6 * np.eye(NJ)
        slope = [(energy(q + h) - energy(q - h)) / 2e-6 for h in step]
        gravity = dynamics.inverse(q, np.zeros(NJ), np.zeros(NJ))
        np.testing.assert_allclose(gravity, slope, atol=1e-5)


@ARMS
def test_motions_stay_within_the_joint_and_speed_limits(robot):
    low, high = build_model(xml=robot.xml).jnt_range.T
    for seed in range(20):
        trajectory = motion(robot, seed)
        assert np.all((trajectory.q > low) & (trajectory.q < high))
        assert np.all(np.abs(trajectory.qd) < robot.velocity_limit)


@ARMS
def test_the_hand_points_down_at_home(robot):
    model = build_model(xml=robot.xml)
    data = mujoco.MjData(model)
    data.qpos[:] = robot.home
    mujoco.mj_kinematics(model, data)
    assert data.site("tcp").xmat[8] < -0.95


@ARMS
def test_computed_torque_with_the_right_model_follows_the_motion(robot):
    trajectory = motion(robot, 1)
    controller = ComputedTorque(20.0, xml=robot.xml)
    run = simulate(controller, trajectory, NOMINAL, robot=robot)
    assert np.abs(run.q - trajectory.q).max() < 0.005
    assert np.all(np.abs(run.torque) < robot.torque_limit)
