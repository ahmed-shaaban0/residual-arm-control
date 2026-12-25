"""Training data for the residual: the torque that the nominal model misses."""

import numpy as np

from .measure import average
from .model import TORQUE_LIMIT, Dynamics
from .simulate import simulate

WINDOW = 10  # control steps averaged into one sample
STRIDE = 5  # control steps between samples


def samples(run, dynamics=None):
    """Inputs (q, qd, qdd) and targets (missing torque) from one recorded motion.

    Only measured states and commanded torques are used.
    """
    dynamics = dynamics or Dynamics()
    inputs, targets = [], []
    for start in range(0, len(run.q) - WINDOW, STRIDE):
        stop = start + WINDOW
        q, qd, qdd, torque = average(
            run.q_measured[start : stop + 1],
            run.qd_measured[start : stop + 1],
            run.torque[start:stop],
        )
        if np.all(np.abs(torque) < TORQUE_LIMIT):
            inputs.append(np.concatenate([q, qd, qdd]))
            targets.append(torque - dynamics.inverse(q, qd, qdd))
    return np.array(inputs), np.array(targets)


def collect(controller, motions):
    """Samples of several motions. motions holds (trajectory, arm, noise seed) triples."""
    dynamics = Dynamics()
    parts = [
        samples(simulate(controller, trajectory, arm, seed), dynamics)
        for trajectory, arm, seed in motions
    ]
    inputs, targets = zip(*parts, strict=True)
    return np.concatenate(inputs), np.concatenate(targets)
