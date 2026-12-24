"""Controllers. Each one maps the measured state to joint torques, once per control step."""

import numpy as np

from .model import NOMINAL, Q_HOME, TORQUE_LIMIT, Dynamics
from .payload import EstimatorSettings, LoadEstimator

ZERO = np.zeros(7)


def joint_inertia():
    """Diagonal of the nominal mass matrix at the home posture."""
    dynamics = Dynamics()
    rest = dynamics.inverse(Q_HOME, ZERO, ZERO)
    return np.array([(dynamics.inverse(Q_HOME, ZERO, unit) - rest)[i]
                     for i, unit in enumerate(np.eye(7))])


class PDGravity:
    """PD feedback plus gravity compensation with the nominal model.

    The gains are scaled by each joint's inertia, so one bandwidth sets them all.
    """

    def __init__(self, bandwidth):
        self.dynamics = Dynamics(NOMINAL)
        inertia = joint_inertia()
        self.kp = bandwidth**2 * inertia
        self.kd = 2 * bandwidth * inertia

    def reset(self, trajectory):
        self.trajectory = trajectory

    def torque(self, k, q, qd):
        ref = self.trajectory
        gravity = self.dynamics.inverse(q, ZERO, ZERO)
        return self.kp * (ref.q[k] - q) + self.kd * (ref.qd[k] - qd) + gravity


class ComputedTorque:
    """Feedback linearisation with the nominal model."""

    def __init__(self, bandwidth, params=NOMINAL):
        self.dynamics = Dynamics(params)
        self.kp = bandwidth**2
        self.kd = 2 * bandwidth

    def reset(self, trajectory):
        self.trajectory = trajectory

    def torque(self, k, q, qd):
        ref = self.trajectory
        acceleration = ref.qdd[k] + self.kp * (ref.q[k] - q) + self.kd * (ref.qd[k] - qd)
        return self.dynamics.inverse(q, qd, acceleration)


class AdaptiveComputedTorque(ComputedTorque):
    """Computed torque whose model carries the load estimated during the motion."""

    def __init__(self, bandwidth, settings=None):
        super().__init__(bandwidth)
        self.estimator = LoadEstimator(settings or EstimatorSettings())

    def reset(self, trajectory):
        super().reset(trajectory)
        self.estimator.reset()
        self.dynamics.load.set(0.0)

    def torque(self, k, q, qd):
        command = super().torque(k, q, qd)
        command = np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT)
        if self.estimator.add(q, qd, command):
            self.dynamics.load.set(self.estimator.mass, self.estimator.com)
        return command
