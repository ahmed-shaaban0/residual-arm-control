"""Controllers that know the delay of the actuators.

They differ from those in controllers.py and learned.py in two ways. The model is
evaluated where the reference will be when the torque arrives, and measured motion is
matched with the torque that was really applied at that time, not with the last command.
The feedback still acts on the error measured now. With a delay of zero they are the
plain controllers.
"""

import numpy as np

from .controllers import ComputedTorque
from .learned import LastLayer
from .measure import Window
from .model import TORQUE_LIMIT, Dynamics
from .payload import LoadEstimator


class DelayedComputedTorque(ComputedTorque):
    """Computed torque for a known delay, in control steps, with an optional network.

    The network is an ensemble whose mean prediction is added to the torque.
    """

    def __init__(self, bandwidth, delay, ensemble=None):
        super().__init__(bandwidth)
        self.delay = delay
        self.ensemble = ensemble

    def torque(self, k, q, qd):
        command, learned = self.propose(k, q, qd)
        self.learn(q, qd, command, learned)
        return command

    def propose(self, k, q, qd):
        """The torque within the limits and the share of the network, without an update."""
        ref = self.trajectory
        arrival = min(k + self.delay, len(ref) - 1)
        acceleration = ref.qdd[arrival] + self.kp * (ref.q[k] - q) + self.kd * (ref.qd[k] - qd)
        q_then = q + ref.q[arrival] - ref.q[k]
        qd_then = qd + ref.qd[arrival] - ref.qd[k]
        learned = self.correction(np.concatenate([q_then, qd_then, ref.qdd[arrival]]))
        command = self.dynamics.inverse(q_then, qd_then, acceleration) + learned
        command += self.offset()
        return np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT), learned

    def correction(self, x):
        """Torque predicted from the state and wanted acceleration at arrival."""
        return 0.0 if self.ensemble is None else self.ensemble.mean(x)

    def offset(self):
        """Torque estimated during the motion that does not depend on the state."""
        return 0.0

    def learn(self, q, qd, command, learned):
        """Use the measured state and the command of one control step."""

    def estimate(self):
        """What the controller has found out so far, in a form that later updates keep."""
        return None

    def missing(self, estimate, state):
        """Torque beyond the nominal model at (q, qd, qdd), according to that estimate."""
        return np.zeros(7)


class DelayedObserver(DelayedComputedTorque):
    """Adds a disturbance observer. With a network it estimates what the network misses."""

    def __init__(self, bandwidth, delay, settings, ensemble=None):
        super().__init__(bandwidth, delay, ensemble)
        self.regression = LastLayer(np.zeros((1, 7)), settings)
        self.window = Window(settings.window, delay)
        self.nominal = Dynamics()

    def reset(self, trajectory):
        super().reset(trajectory)
        self.regression.reset()
        self.window.reset()

    def offset(self):
        return self.regression.weights[0]

    def estimate(self):
        return self.offset()

    def missing(self, estimate, state):
        return estimate + self.correction(np.concatenate(state))

    def learn(self, q, qd, command, learned):
        # Without the share of the network, the window gives the torque left to explain.
        measurement = self.window.add(q, qd, command - learned)
        if measurement is not None:
            missing = measurement[3] - self.nominal.inverse(*measurement[:3])
            self.regression.update(np.ones(1), missing)


class DelayedOnline(DelayedComputedTorque):
    """One network of the ensemble, whose last layer is updated while the arm moves."""

    def __init__(self, bandwidth, delay, settings, ensemble, member=0):
        super().__init__(bandwidth, delay, ensemble)
        self.member = member
        self.regression = LastLayer(ensemble.last_layer(member), settings)
        self.window = Window(settings.window, delay)
        self.nominal = Dynamics()

    def reset(self, trajectory):
        super().reset(trajectory)
        self.regression.reset()
        self.window.reset()

    def correction(self, x):
        return self.missing(self.regression.weights, [x])

    def estimate(self):
        return self.regression.weights

    def missing(self, estimate, state):
        output = self.ensemble.features(np.concatenate(state), self.member) @ estimate
        return self.ensemble.y_mean + self.ensemble.y_std * output

    def learn(self, q, qd, command, learned):
        measurement = self.window.add(q, qd, command)
        if measurement is None:
            return
        *state, torque = measurement
        missing = torque - self.nominal.inverse(*state)
        features = self.ensemble.features(np.concatenate(state), self.member)
        self.regression.update(features, (missing - self.ensemble.y_mean) / self.ensemble.y_std)


class DelayedLoadEstimation(DelayedComputedTorque):
    """The model carries the load estimated during the motion. settings.lag is the delay."""

    def __init__(self, bandwidth, settings):
        super().__init__(bandwidth, settings.lag)
        self.estimator = LoadEstimator(settings)
        self.nominal, self.loaded = Dynamics(), Dynamics()

    def reset(self, trajectory):
        super().reset(trajectory)
        self.estimator.reset()
        self.dynamics.load.set(0.0)

    def estimate(self):
        return self.estimator.mass, self.estimator.com

    def missing(self, estimate, state):
        self.loaded.load.set(*estimate)
        return self.loaded.inverse(*state) - self.nominal.inverse(*state)

    def learn(self, q, qd, command, learned):
        if self.estimator.add(q, qd, command):
            self.dynamics.load.set(self.estimator.mass, self.estimator.com)
