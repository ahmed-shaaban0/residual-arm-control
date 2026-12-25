"""Computed torque plus a learned estimate of the torque that the model misses.

All controllers here give the network the measured position and velocity and the
wanted acceleration of the reference.
"""

import numpy as np

from .controllers import ComputedTorque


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
