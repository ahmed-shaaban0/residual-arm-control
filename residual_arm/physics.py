"""The ten inertial parameters of the load as a model, with offsets and a learned rest.

The torque of a rigid load at the hand is linear in ten parameters: its mass m, the
moment m c of its centre of mass c, and the six entries of its inertia about the hand
tip. A Kalman filter estimates them while the arm moves, together with an offset torque
per joint and, with a network, the weight of the network's prediction on each joint.
The network is meant to predict what is missing besides the load.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from .delay import DelayedComputedTorque
from .measure import Window
from .model import DT, NJ, Dynamics
from .payload import JOINT_NOISE, _skew

LOAD_STD = np.array([2.0] + [0.2] * 3 + [0.02] * 6)  # kg, kg m, kg m^2


def _inertia_map(v):
    """The 3 by 6 matrix that gives I v from (Ixx, Iyy, Izz, Ixy, Ixz, Iyz)."""
    x, y, z = v
    return np.array([[x, 0, 0, y, z, 0], [0, y, 0, x, 0, z], [0, 0, z, 0, x, y]], float)


class InertialRegressor:
    """The 7 by 10 matrix from the load parameters to joint torques.

    The parameters are m, m c and I, all in the frame at the hand tip.
    """

    def __init__(self, dynamics):
        self.model, self.data = dynamics.model, dynamics.data
        self.site = self.model.site("tcp").id
        self.body = self.model.body("load").id
        self.jacp, self.jacr = np.empty((3, NJ)), np.empty((3, NJ))
        self.djacp, self.djacr = np.empty((3, NJ)), np.empty((3, NJ))

    def __call__(self, qd, qdd):
        """Matrix at the state of the last call to Dynamics.inverse."""
        model, data = self.model, self.data
        point = data.site_xpos[self.site]
        mujoco.mj_jacSite(model, data, self.jacp, self.jacr, self.site)
        mujoco.mj_jacDot(model, data, self.djacp, self.djacr, point, self.body)
        rotation = data.site_xmat[self.site].reshape(3, 3)
        omega = rotation.T @ (self.jacr @ qd)
        alpha = rotation.T @ (self.jacr @ qdd + self.djacr @ qd)
        # Acceleration of the hand tip with gravity counted as an upward acceleration.
        accel = rotation.T @ (self.jacp @ qdd + self.djacp @ qd - model.opt.gravity)
        jp, jr = rotation.T @ self.jacp, rotation.T @ self.jacr
        w = _skew(omega)
        out = np.empty((NJ, 10))
        out[:, 0] = jp.T @ accel
        out[:, 1:4] = jp.T @ (_skew(alpha) + w @ w) - jr.T @ _skew(accel)
        out[:, 4:] = jr.T @ (_inertia_map(alpha) + w @ _inertia_map(omega))
        return out


def true_parameters(mass, com, radius):
    """The ten parameters of a solid ball with its centre at com."""
    com = np.asarray(com, float)
    inertia = 0.4 * mass * radius**2 * np.eye(3)
    inertia += mass * (com @ com * np.eye(3) - np.outer(com, com))
    six = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    return np.concatenate([[mass], mass * com, six])


@dataclass(frozen=True)
class FilterSettings:
    window: int = 10  # control steps averaged into one measurement
    load_memory: float = 1.0  # seconds, time constant of each group of unknowns
    load_std: float = 1.0  # prior standard deviation in units of LOAD_STD
    offset_memory: float = 0.02
    offset_std: float = 3.0  # in units of JOINT_NOISE
    net_std: float = 0.1  # of the weight of the network around 1


class Filter:
    """Kalman filter for unknowns that drift back to their prior (Ornstein-Uhlenbeck)."""

    def __init__(self, settings, network):
        groups = [(10, settings.load_memory), (NJ, settings.offset_memory)]
        std = [settings.load_std * LOAD_STD, settings.offset_std * JOINT_NOISE]
        start = [np.zeros(17)]
        if network:
            groups.append((NJ, settings.load_memory))
            std.append(np.full(NJ, settings.net_std))
            start.append(np.ones(NJ))
        self.start = np.concatenate(start)
        self.spread = np.diag(np.concatenate(std) ** 2)
        keep = np.concatenate(
            [np.full(n, np.exp(-settings.window * DT / memory)) for n, memory in groups]
        )
        self.keep = keep
        self.keep_both = np.outer(keep, keep)
        self.drift = (1 - keep**2) * np.diag(self.spread)
        self.noise = np.diag(JOINT_NOISE**2)
        self.reset()

    def reset(self):
        self.mean = self.start.copy()
        self.cov = self.spread.copy()

    def update(self, matrix, target):
        """One step with the measurement target = matrix @ unknowns + noise."""
        self.mean = self.start + self.keep * (self.mean - self.start)
        cov = self.keep_both * self.cov
        cov[np.diag_indices_from(cov)] += self.drift
        cross = cov @ matrix.T
        gain = np.linalg.solve(matrix @ cross + self.noise, cross.T).T
        self.mean = self.mean + gain @ (target - matrix @ self.mean)
        cov = cov - gain @ cross.T
        self.cov = 0.5 * (cov + cov.T)


class PhysicsController(DelayedComputedTorque):
    """Computed torque plus the estimated load, offsets and, optionally, a learned rest.

    delay is the number of control steps that the controller believes in.
    """

    def __init__(self, bandwidth, delay, settings, ensemble=None):
        super().__init__(bandwidth, delay, ensemble)
        self.filter = Filter(settings, ensemble is not None)
        self.window = Window(settings.window, delay)
        self.nominal = Dynamics()
        self.regressor = InertialRegressor(self.nominal)

    def reset(self, trajectory):
        super().reset(trajectory)
        self.filter.reset()
        self.window.reset()

    def correction(self, x):
        q, qd, qdd = x[:NJ], x[NJ : 2 * NJ], x[2 * NJ :]
        self.nominal.inverse(q, qd, qdd)
        theta, offset = self.filter.mean[:10], self.filter.mean[10:17]
        torque = self.regressor(qd, qdd) @ theta + offset
        if self.ensemble is not None:
            torque += self.filter.mean[17:] * self.ensemble.mean(x)
        return torque

    def learn(self, q, qd, command, learned):
        measurement = self.window.add(q, qd, command)
        if measurement is None:
            return
        q_mean, qd_mean, qdd, torque = measurement
        missing = torque - self.nominal.inverse(q_mean, qd_mean, qdd)
        matrix = [self.regressor(qd_mean, qdd), np.eye(NJ)]
        if self.ensemble is not None:
            x = np.concatenate([q_mean, qd_mean, qdd])
            matrix.append(np.diag(self.ensemble.mean(x)))
        self.filter.update(np.hstack(matrix), missing)
