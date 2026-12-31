"""Forces from outside, and detectors that find them from the recorded motion.

A detector reads the measured angles and velocities and the commanded torques. Its
signal is the part of the joint torque that its model does not explain. prepare() turns
one run into what all detectors share; the detectors work on many runs at once, with
arrays of shape (runs, samples, ...). Sample j ends at control step FIRST + STRIDE * j.
No detector uses anything that comes after the sample it judges.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from .measure import average
from .model import DT, NJ, TRUE_ARM, Dynamics
from .payload import JOINT_NOISE
from .physics import LOAD_STD, InertialRegressor

STRIDE = 4  # control steps between samples
WINDOWS = (8, 16, 32)  # control steps averaged into one measurement
FIRST = 36  # end of the first sample, after the longest window and the delay
DELAY = TRUE_ARM.delay_steps
RAMP = 0.02  # seconds, rise and fall of a push
FOREARM = ("link5", (0.0, 0.0, -0.12))  # body and point of a push on the forearm
HAND = ("load", (0.0, 0.0, 0.0))


@dataclass(frozen=True)
class Push:
    """One push: onset and length in seconds, force in N in the world frame."""

    onset: float
    duration: float
    force: tuple
    place: str = "hand"

    def share(self, t):
        """Share of the full force at time t."""
        since = t - self.onset
        return float(np.clip(min(since, self.duration - since) / RAMP, 0.0, 1.0))


def _apply(model, data, force, body_name, offset):
    """Joint torques of a force at a point of a body, at the present state."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    body = model.body(body_name).id
    point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset
    torque = np.zeros(NJ)
    mujoco.mj_applyFT(model, data, force, np.zeros(3), point, body, torque)
    return torque


class Pushing:
    """The external torques of one push, for simulate()."""

    def __init__(self, push):
        self.push = push

    def __call__(self, k, model, data):
        share = self.push.share(k * DT)
        if share == 0.0:
            return 0.0
        body, offset = HAND if self.push.place == "hand" else FOREARM
        return _apply(model, data, share * np.array(self.push.force), body, np.array(offset))


class Wall:
    """A stiff plane that appears across the path of the hand.

    point lies on the plane and normal points into the obstacle. force records the size
    of the contact force at every step.
    """

    def __init__(self, point, normal, start, steps, stiffness=2e4, damping=100.0):
        self.point, self.normal = np.array(point), np.array(normal)
        self.start, self.stiffness, self.damping = start, stiffness, damping
        self.force = np.zeros(steps)

    def __call__(self, k, model, data):
        if k < self.start:
            return 0.0
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        site = model.site("tcp").id
        depth = (data.site_xpos[site] - self.point) @ self.normal
        if depth <= 0:
            return 0.0
        jacobian = np.empty((3, NJ))
        mujoco.mj_jacSite(model, data, jacobian, None, site)
        speed = (jacobian @ data.qvel) @ self.normal
        self.force[k] = max(0.0, self.stiffness * depth + self.damping * speed)
        body, offset = HAND
        return _apply(model, data, -self.force[k] * self.normal, body, np.array(offset))


def sample_steps(steps):
    """Control step at which each sample ends."""
    return np.arange(FIRST, steps, STRIDE)


class Preparer:
    """Computes the shared quantities of one run with the nominal model."""

    def __init__(self):
        self.nominal = Dynamics()
        self.regressor = InertialRegressor(self.nominal)

    def __call__(self, run):
        q, qd, torque = run.q_measured, run.qd_measured, run.torque
        out = {"z": self.momentum_input(q, qd, torque)}
        ends = sample_steps(len(q))
        for window in WINDOWS:
            missing = np.empty((len(ends), NJ), np.float32)
            x = np.empty((len(ends), 3 * NJ), np.float32)
            phi = np.empty((len(ends), NJ, 10), np.float32)
            for j, end in enumerate(ends):
                start = end - window
                q_mean, qd_mean, qdd, applied = average(
                    q[start : end + 1], qd[start : end + 1], torque[start - DELAY : end - DELAY]
                )
                missing[j] = applied - self.nominal.inverse(q_mean, qd_mean, qdd)
                phi[j] = self.regressor(qd_mean, qdd)
                x[j] = np.concatenate([q_mean, qd_mean, qdd])
            out.update({f"missing{window}": missing, f"x{window}": x, f"phi{window}": phi})
        return out

    def momentum_input(self, q, qd, torque, eps=1e-6):
        """Change of the momentum that the applied torque and the model leave unexplained.

        The momentum is p = M(q) qd, and by the model dp/dt = torque + dM/dt qd - h(q, qd)
        with h the torque that holds the velocity. Row k belongs to control step k.
        """
        zero = np.zeros(NJ)
        inverse = self.nominal.inverse
        momentum = np.empty((len(q), NJ))
        drift = np.empty((len(q), NJ))
        for k in range(len(q)):
            momentum[k] = inverse(q[k], zero, qd[k]) - inverse(q[k], zero, zero)
            ahead = q[k] + eps * qd[k]
            moved = inverse(ahead, zero, qd[k]) - inverse(ahead, zero, zero)
            drift[k] = (moved - momentum[k]) / eps - inverse(q[k], qd[k], zero)
        applied = torque[np.maximum(np.arange(len(q)) - DELAY, 0)]
        out = np.zeros((len(q), NJ), np.float32)
        out[:-1] = np.diff(momentum, axis=0) / DT - applied[:-1] - drift[:-1]
        return out


def smooth(x, keep):
    """Exponential average along the sample axis, starting at the first sample."""
    out = np.empty_like(x)
    state = x[:, 0].copy()
    for j in range(x.shape[1]):
        state = keep * state + (1 - keep) * x[:, j]
        out[:, j] = state
    return out


def momentum_signal(z, gain):
    """The residual of the momentum observer at every sample (De Luca and Mattone, 2005)."""
    ends = sample_steps(z.shape[1])
    keep = 1 - min(gain * DT, 1.0)
    state = np.zeros((len(z), NJ))
    out = np.empty((len(z), len(ends), NJ), np.float32)
    j = 0
    for k in range(ends[-1]):
        state = keep * state + (1 - keep) * z[:, k]
        if k + 1 == ends[j]:
            out[:, j] = state
            j += 1
    return out


def observer_signal(missing, memory):
    """The disturbance observer: a running average of the missing torque."""
    return smooth(missing, np.exp(-STRIDE * DT / memory))


def _from_blocks(estimate, update, samples, window, start, predict):
    """Prediction errors of an estimate that is updated once per window.

    The estimate that judges a sample was made from windows that end before that
    sample's window begins.
    """
    step = window // STRIDE
    history = [start]
    for j in range(0, samples, step):
        estimate = update(j)
        history.append(estimate)
    out = []
    for j in range(samples):
        out.append(predict(j, history[j // step]))
    return np.stack(out, axis=1)


def load_signal(missing, phi, window, memory, noise):
    """Missing torque after recursive least squares on mass and centre of mass."""
    runs, samples = missing.shape[:2]
    weight = 1.0 / (noise * JOINT_NOISE) ** 2
    prior = np.diag(1.0 / np.array([2.0, 0.05, 0.05, 0.05]) ** 2)
    keep = np.exp(-window * DT / memory)
    information = np.tile(prior, (runs, 1, 1))
    vector = np.zeros((runs, 4))
    matrix = phi[..., :4]

    def update(j):
        nonlocal information, vector
        weighted = matrix[:, j].transpose(0, 2, 1) * weight
        information = keep * information + (1 - keep) * prior + weighted @ matrix[:, j]
        vector = keep * vector + (weighted @ missing[:, j, :, None])[..., 0]
        return _physical(np.linalg.solve(information, vector[..., None])[..., 0])

    def predict(j, theta):
        return missing[:, j] - (matrix[:, j] @ theta[..., None])[..., 0]

    return _from_blocks(None, update, samples, window, np.zeros((runs, 4)), predict)


def _physical(theta):
    """Mass and moment limited as in LoadEstimator."""
    mass = np.clip(theta[:, 0], 0.0, 5.0)
    com = theta[:, 1:] / np.maximum(mass, 0.1)[:, None]
    com *= np.minimum(1.0, 0.15 / np.maximum(np.linalg.norm(com, axis=1), 1e-9))[:, None]
    return np.column_stack([mass, mass[:, None] * com])


def filter_signal(missing, phi, window, settings, net=None):
    """Missing torque after the filter on ten load parameters, offsets and a network.

    settings is a physics.FilterSettings. net holds the network's prediction per sample.
    """
    runs, samples = missing.shape[:2]
    groups = [(10, settings.load_memory), (NJ, settings.offset_memory)]
    std = [settings.load_std * LOAD_STD, settings.offset_std * JOINT_NOISE]
    start = [np.zeros(10 + NJ)]
    if net is not None:
        groups.append((NJ, settings.load_memory))
        std.append(np.full(NJ, settings.net_std))
        start.append(np.ones(NJ))
    start = np.concatenate(start)
    size = len(start)
    spread = np.diag(np.concatenate(std) ** 2)
    keep = np.concatenate([np.full(n, np.exp(-window * DT / memory)) for n, memory in groups])
    keep_both = np.outer(keep, keep)
    drift = np.diag((1 - keep**2) * np.diag(spread))
    noise = np.diag(JOINT_NOISE**2)
    mean = np.tile(start, (runs, 1))
    cov = np.tile(spread, (runs, 1, 1))
    matrix = np.zeros((runs, NJ, size))
    matrix[:, :, 10 : 10 + NJ] = np.eye(NJ)
    joint = np.arange(NJ)

    def update(j):
        nonlocal mean, cov
        matrix[:, :, :10] = phi[:, j]
        if net is not None:
            matrix[:, joint, 10 + NJ + joint] = net[:, j]
        mean = start + keep * (mean - start)
        cov = keep_both * cov + drift
        cross = cov @ matrix.transpose(0, 2, 1)
        gain = np.linalg.solve(matrix @ cross + noise, cross.transpose(0, 2, 1)).transpose(0, 2, 1)
        error = missing[:, j] - (matrix @ mean[..., None])[..., 0]
        mean = mean + (gain @ error[..., None])[..., 0]
        cov = cov - gain @ cross.transpose(0, 2, 1)
        cov = 0.5 * (cov + cov.transpose(0, 2, 1))
        return mean

    def predict(j, estimate):
        out = missing[:, j] - (phi[:, j] @ estimate[:, :10, None])[..., 0]
        out -= estimate[:, 10 : 10 + NJ]
        if net is not None:
            out -= estimate[:, 10 + NJ :] * net[:, j]
        return out

    return _from_blocks(None, update, samples, window, np.tile(start, (runs, 1)), predict)


def online_signal(missing, features, y_mean, y_std, last_layer, window, memory, prior):
    """Missing torque after a last layer that is updated while the arm moves.

    features has a constant as its last entry; prior holds the precision of each.
    """
    runs, samples = missing.shape[:2]
    keep = np.exp(-window * DT / memory)
    prior_matrix = np.diag(prior)
    precision = np.tile(prior_matrix, (runs, 1, 1))
    start = prior_matrix @ last_layer
    vector = np.tile(start, (runs, 1, 1))
    target = (missing - y_mean) / y_std

    def update(j):
        nonlocal precision, vector
        f = features[:, j]
        precision = keep * precision + (1 - keep) * prior_matrix + f[:, :, None] * f[:, None, :]
        vector = keep * vector + (1 - keep) * start + f[:, :, None] * target[:, j, None, :]
        return np.linalg.solve(precision, vector)

    def predict(j, weights):
        output = (features[:, j, None, :] @ weights)[:, 0]
        return missing[:, j] - (y_mean + y_std * output)

    return _from_blocks(
        None, update, samples, window, np.tile(last_layer, (runs, 1, 1)), predict
    )


def network_features(network, x, member=0):
    """Last hidden layer and a constant of one member, for many inputs at once."""
    w1, b1, w2, b2 = (w[member].astype(np.float32) for w in network.weights[:4])
    normal = ((x - network.x_mean) / network.x_std).astype(np.float32)
    hidden = np.tanh(np.tanh(normal @ w1 + b1[0]) @ w2 + b2[0])
    return np.concatenate([hidden, np.ones(hidden.shape[:-1] + (1,), np.float32)], axis=-1)


def network_output(network, x, member=0):
    """Torque that one member predicts, for many inputs at once."""
    last = network.last_layer(member).astype(np.float32)
    return network.y_mean + network.y_std * (network_features(network, x, member) @ last)


def remove_baseline(signal, time_constant, gap):
    """Subtract the slow average of the signal as it was gap samples ago."""
    if time_constant is None:
        return signal
    slow = smooth(signal, np.exp(-STRIDE * DT / time_constant))
    if gap:
        slow = np.concatenate([np.repeat(slow[:, :1], gap, axis=1), slow[:, :-gap]], axis=1)
    return signal - slow


def statistic(signal, spread, combine):
    """One number per sample: the signal in units of its usual spread on each joint."""
    scaled = np.abs(signal / spread)
    if combine == "max":
        return scaled.max(axis=-1)
    return np.sqrt(np.mean(scaled**2, axis=-1))


def alarm_peaks(values, apart, count):
    """The largest values that lie at least apart samples from each other in their run.

    values has shape (runs, samples). Returns up to count values, largest first.
    """
    flat = values.ravel()
    top = min(len(flat), max(2000, 4 * apart * count))
    order = np.argpartition(flat, -top)[-top:]
    order = order[np.argsort(flat[order])[::-1]]
    taken, peaks = {}, []
    for index in order:
        run, j = divmod(int(index), values.shape[1])
        if all(abs(j - other) >= apart for other in taken.get(run, ())):
            peaks.append(flat[index])
            if len(peaks) == count:
                break
        taken.setdefault(run, []).append(j)
    return np.array(peaks)


def detections(values, threshold, ends, pushes, after=0.2):
    """Delay in seconds of the alarm for each run's push, nan if it was missed.

    values has one row per run and ends the control step of each sample. An alarm that
    is already on when the push starts does not count.
    """
    times = ends * DT
    delays = np.full(len(pushes), np.nan)
    for i, push in enumerate(pushes):
        inside = (times > push.onset) & (times <= push.onset + push.duration + after)
        first = np.argmax(inside)
        if values[i, first - 1] > threshold:
            continue
        over = inside & (values[i] > threshold)
        if over.any():
            delays[i] = times[np.argmax(over)] - push.onset
    return delays
