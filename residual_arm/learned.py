"""Computed torque plus a learned estimate of the torque that the model misses.

All controllers here give the network the measured position and velocity and the
wanted acceleration of the reference.
"""

from dataclasses import dataclass

import numpy as np

from .controllers import ComputedTorque
from .measure import Window
from .model import DT, TORQUE_LIMIT, Dynamics


class ResidualController(ComputedTorque):
    """Computed torque plus the mean prediction of the ensemble."""

    def __init__(self, bandwidth, ensemble):
        super().__init__(bandwidth)
        self.ensemble = ensemble

    def torque(self, k, q, qd):
        x = np.concatenate([q, qd, self.trajectory.qdd[k]])
        return super().torque(k, q, qd) + self.correction(x)

    def correction(self, x):
        return self.ensemble.predict(x)[0][0]


def gate(disagreement, scale):
    """Share of the correction that is kept: 1 when the members agree, 0 far from it."""
    return np.exp(-((disagreement / scale) ** 2))


class GatedResidualController(ResidualController):
    """The correction shrinks as the members of the ensemble disagree."""

    def __init__(self, bandwidth, ensemble, scale):
        super().__init__(bandwidth, ensemble)
        self.scale = scale

    def reset(self, trajectory):
        super().reset(trajectory)
        self.gate_sum, self.count = 0.0, 0

    def correction(self, x):
        mean, disagreement = self.ensemble.predict(x)
        g = gate(disagreement[0], self.scale)
        self.gate_sum += g
        self.count += 1
        return g * mean[0]

    @property
    def mean_gate(self):
        return self.gate_sum / self.count


@dataclass(frozen=True)
class OnlineSettings:
    window: int = 10  # control steps averaged into one measurement
    memory: float = 0.5  # seconds, time constant of the forgetting
    prior: float = 0.1  # precision of the prior around the trained last layer


class LastLayer:
    """Bayesian linear regression with forgetting on the last layer of a network.

    All joints share the features and so the precision matrix. Forgetting pulls the
    weights back to the trained ones, which are the mean of the prior. prior is the
    precision of each feature; without it all have that of the settings.
    """

    def __init__(self, weights, settings, prior=None):
        self.start = weights
        if prior is None:
            prior = np.full(len(weights), settings.prior)
        self.prior = np.diag(prior)
        self.keep = np.exp(-settings.window * DT / settings.memory)
        self.reset()

    def reset(self):
        self.precision = self.prior.copy()
        self.vector = self.prior @ self.start
        self.weights = self.start

    def update(self, features, target):
        """One step from the features of a state and the output seen there."""
        lost = 1 - self.keep
        self.precision = (
            self.keep * self.precision + lost * self.prior + np.outer(features, features)
        )
        self.vector = (
            self.keep * self.vector + lost * (self.prior @ self.start) + np.outer(features, target)
        )
        self.weights = np.linalg.solve(self.precision, self.vector)


class OnlineResidualController(ComputedTorque):
    """One network of the ensemble, whose last layer is updated while the arm moves."""

    def __init__(self, bandwidth, ensemble, settings=None, member=0):
        super().__init__(bandwidth)
        settings = settings or OnlineSettings()
        self.ensemble, self.member = ensemble, member
        self.regression = LastLayer(ensemble.last_layer(member), settings)
        self.window = Window(settings.window)
        self.nominal = Dynamics()  # for the torque that the measurement misses

    def reset(self, trajectory):
        super().reset(trajectory)
        self.regression.reset()
        self.window.reset()

    def torque(self, k, q, qd):
        x = np.concatenate([q, qd, self.trajectory.qdd[k]])
        output = self.features(x) @ self.regression.weights
        command = super().torque(k, q, qd) + self.ensemble.y_mean + self.ensemble.y_std * output
        command = np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT)
        self.learn(q, qd, command)
        return command

    def features(self, x):
        return self.ensemble.features(x, self.member)

    def learn(self, q, qd, command):
        measurement = self.window.add(q, qd, command)
        if measurement is None:
            return
        q_mean, qd_mean, qdd, torque = measurement
        if np.all(np.abs(torque) < TORQUE_LIMIT):
            missing = torque - self.nominal.inverse(q_mean, qd_mean, qdd)
            target = (missing - self.ensemble.y_mean) / self.ensemble.y_std
            self.regression.update(self.features(np.concatenate([q_mean, qd_mean, qdd])), target)


class DisturbanceObserver(ComputedTorque):
    """Computed torque plus a running estimate of the missing torque on each joint.

    This is the online update with a constant as its only feature and nothing learned,
    so it shows what fast regression on recent torque errors does on its own.
    """

    def __init__(self, bandwidth, settings=None):
        super().__init__(bandwidth)
        settings = settings or OnlineSettings()
        self.regression = LastLayer(np.zeros((1, 7)), settings)
        self.window = Window(settings.window)
        self.nominal = Dynamics()

    def reset(self, trajectory):
        super().reset(trajectory)
        self.regression.reset()
        self.window.reset()

    def torque(self, k, q, qd):
        command = super().torque(k, q, qd) + self.regression.weights[0]
        command = np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT)
        measurement = self.window.add(q, qd, command)
        if measurement is not None and np.all(np.abs(measurement[3]) < TORQUE_LIMIT):
            missing = measurement[3] - self.nominal.inverse(*measurement[:3])
            self.regression.update(np.ones(1), missing)
        return command
