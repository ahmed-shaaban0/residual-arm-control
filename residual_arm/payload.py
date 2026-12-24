"""Recursive least squares on the mass and centre of mass of the load.

The torque that the load adds is close to linear in theta = (m, m*cx, m*cy, m*cz),
with c the centre of mass in the frame at the hand tip.
The one term that is quadratic in c is small and left out.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from .model import DT, LOAD_RADIUS, NJ, TORQUE_LIMIT, Dynamics

# Relative size of the unexplained torque on each joint, Nm.
JOINT_NOISE = np.array([2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5])
MAX_MASS = 5.0  # kg
MAX_OFFSET = 0.15  # m


def _skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


class Regressor:
    """The 7 by 4 matrix that maps theta to joint torques."""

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

        omega = self.jacr @ qd
        alpha = self.jacr @ qdd + self.djacr @ qd
        # Acceleration of the hand tip with gravity counted as an upward acceleration.
        accel = self.jacp @ qdd + self.djacp @ qd - model.opt.gravity
        w = _skew(omega)
        out = np.empty((NJ, 4))
        out[:, 0] = self.jacp.T @ accel + self.jacr.T @ (0.4 * LOAD_RADIUS**2 * alpha)
        force = self.jacp.T @ (_skew(alpha) + w @ w)
        moment = self.jacr.T @ _skew(accel)
        out[:, 1:] = (force - moment) @ rotation
        return out


@dataclass(frozen=True)
class EstimatorSettings:
    window: int = 10  # control steps averaged into one measurement
    memory: float = 2.0  # seconds, time constant of the forgetting
    noise: float = 1.0  # scale of JOINT_NOISE
    prior_mass: float = 2.0  # kg, standard deviation of the prior around no load
    prior_moment: float = 0.2  # kg m
    lag: int = 0  # assumed actuator delay in control steps


class LoadEstimator:
    """Estimates the load from measured states and commanded torques.

    Each measurement covers a short window. Its acceleration is the velocity change
    over the window, so it matches the mean torque over the same window.
    """

    def __init__(self, settings=EstimatorSettings()):
        self.settings = settings
        self.dynamics = Dynamics()  # nominal arm without a load
        self.regressor = Regressor(self.dynamics)
        self.weight = 1.0 / (settings.noise * JOINT_NOISE) ** 2
        self.prior = np.diag(
            1.0 / np.array([settings.prior_mass] + [settings.prior_moment] * 3) ** 2
        )
        self.keep = np.exp(-settings.window * DT / settings.memory)
        self.reset()

    def reset(self):
        self.information = self.prior.copy()
        self.vector = np.zeros(4)
        self.states = []
        self.commands = [np.zeros(NJ)] * self.settings.lag
        self.mass, self.com = 0.0, np.zeros(3)

    def add(self, q, qd, command):
        """Take one control step. Returns True when the estimate has changed."""
        window = self.settings.window
        self.states.append((q, qd))
        self.commands.append(command)
        if len(self.states) <= window:
            return False

        q_mean = sum(s[0] for s in self.states[1:-1]) + 0.5 * (self.states[0][0] + q)
        qd_mean = sum(s[1] for s in self.states[1:-1]) + 0.5 * (self.states[0][1] + qd)
        q_mean, qd_mean = q_mean / window, qd_mean / window
        qdd = (qd - self.states[0][1]) / (window * DT)
        torque = sum(self.commands[:window]) / window

        # A saturated command is not the torque the model needs, so it is skipped.
        if np.all(np.abs(torque) < TORQUE_LIMIT):
            self.update(q_mean, qd_mean, qdd, torque)
        self.states = self.states[-1:]
        self.commands = self.commands[window:]
        return True

    def update(self, q, qd, qdd, torque):
        """One least-squares step from a state, its acceleration and the torque applied."""
        unexplained = torque - self.dynamics.inverse(q, qd, qdd)
        phi = self.regressor(qd, qdd)
        weighted = phi.T * self.weight
        self.information = (
            self.keep * self.information + (1 - self.keep) * self.prior + weighted @ phi
        )
        self.vector = self.keep * self.vector + weighted @ unexplained
        theta = np.linalg.solve(self.information, self.vector)
        self.mass = float(np.clip(theta[0], 0.0, MAX_MASS))
        com = theta[1:] / max(self.mass, 0.1)
        self.com = com * min(1.0, MAX_OFFSET / max(np.linalg.norm(com), 1e-9))
