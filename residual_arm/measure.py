"""Measurements of the arm over short windows of motion.

The acceleration is the velocity change over the window, so it matches the mean
torque over the same window. This keeps the sensor noise in it small.
"""

import numpy as np

from .model import DT


def average(q, qd, torque):
    """Mean state, acceleration and torque of one window.

    q and qd have one row more than torque: the states at both ends of each control step.
    """
    steps = len(torque)
    q_mean = (q[1:-1].sum(axis=0) + 0.5 * (q[0] + q[-1])) / steps
    qd_mean = (qd[1:-1].sum(axis=0) + 0.5 * (qd[0] + qd[-1])) / steps
    qdd = (qd[-1] - qd[0]) / (steps * DT)
    return q_mean, qd_mean, qdd, torque.sum(axis=0) / steps


class Window:
    """Collects control steps and gives one measurement per full window."""

    def __init__(self, length, lag=0):
        self.length = length
        self.lag = lag  # assumed actuator delay in control steps
        self.reset()

    def reset(self):
        self.states = []
        self.commands = []
        self.skip = self.lag  # steps whose torque was commanded before the start

    def add(self, q, qd, command):
        """Take one control step. Returns a measurement when a window is complete."""
        self.commands.append(command)
        if self.skip > 0:
            self.skip -= 1
            return None
        self.states.append((q, qd))
        if len(self.states) <= self.length:
            return None
        q_all, qd_all = map(np.array, zip(*self.states, strict=True))
        result = average(q_all, qd_all, np.array(self.commands[: self.length]))
        self.states = self.states[-1:]
        self.commands = self.commands[self.length :]
        return result
