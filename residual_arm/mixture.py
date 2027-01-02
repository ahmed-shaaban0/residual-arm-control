"""Several controllers at once, weighted by how well each explains the last torques.

Every expert is a complete controller of delay.py with its own settings. The command is
the weighted mean of their commands. All experts see the same motion and learn from the
command that was really sent, so an expert without weight stays up to date.

The weight of an expert is its likelihood: the errors with which it predicted the torque
of the last measurements, with forgetting. The prediction is made with what the expert
knew one measurement earlier, so no expert is judged on motion it has already used.
"""

from dataclasses import dataclass

import numpy as np

from .measure import Window
from .model import DT, TORQUE_LIMIT, Dynamics
from .payload import JOINT_NOISE


@dataclass(frozen=True)
class MixtureSettings:
    memory: float = 0.1  # seconds, time constant of the forgetting
    scale: float = 0.3  # standard deviation of a prediction error, in units of JOINT_NOISE
    window: int = 10  # control steps averaged into one measurement


class Mixture:
    """A weighted mean of controllers. With an infinite scale all weights are equal."""

    def __init__(self, experts, delay, settings=None):
        self.experts = experts
        self.settings = settings = settings or MixtureSettings()
        self.keep = np.exp(-settings.window * DT / settings.memory)
        self.window = Window(settings.window, delay)
        self.nominal = Dynamics()

    def reset(self, trajectory):
        for expert in self.experts:
            expert.reset(trajectory)
        self.window.reset()
        self.evidence = np.zeros(len(self.experts))
        self.weights = np.full(len(self.experts), 1 / len(self.experts))
        self.known = [expert.estimate() for expert in self.experts]
        self.weight_sum, self.count = np.zeros(len(self.experts)), 0

    def torque(self, k, q, qd):
        proposals = [expert.propose(k, q, qd) for expert in self.experts]
        command = sum(w * p[0] for w, p in zip(self.weights, proposals, strict=True))
        command = np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT)
        self.weight_sum += self.weights
        self.count += 1
        measurement = self.window.add(q, qd, command)
        if measurement is not None:
            self.judge(measurement)
        for expert, (_, learned) in zip(self.experts, proposals, strict=True):
            expert.learn(q, qd, command, learned)
        if measurement is not None:
            self.known = [expert.estimate() for expert in self.experts]
        return command

    def judge(self, measurement):
        """Update the weights with the prediction errors of one measurement."""
        *state, torque = measurement
        missing = torque - self.nominal.inverse(*state)
        scale = self.settings.scale * JOINT_NOISE
        for i, (expert, known) in enumerate(zip(self.experts, self.known, strict=True)):
            error = (missing - expert.missing(known, state)) / scale
            self.evidence[i] = self.keep * self.evidence[i] - 0.5 * error @ error
        weights = np.exp(self.evidence - self.evidence.max())
        self.weights = weights / weights.sum()

    @property
    def mean_weights(self):
        """Mean weight of every expert since the last reset."""
        return self.weight_sum / self.count
