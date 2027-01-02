"""Reference motions: smooth random joint motions and hand paths."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .model import DT, NJ, Q_HOME, VELOCITY_LIMIT, build_model

AMPLITUDE = np.array([1.2, 0.7, 1.0, 0.7, 1.2, 0.9, 1.5])  # largest swing per joint, rad
FREQUENCY = (0.05, 0.4)  # Hz
HARMONICS = 3
RAMP = 1.0  # seconds to get from rest to full speed


@dataclass(frozen=True)
class Trajectory:
    """Joint positions, velocities and accelerations, one row per control step."""

    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray

    def __len__(self):
        return len(self.q)


def warped_time(t, ramp=RAMP):
    """Time that starts at rest and runs at full rate after the ramp, with derivatives."""
    x = np.clip(t / ramp, 0.0, 1.0)
    s = np.where(t < ramp, ramp * (x**3 - 0.5 * x**4), t - 0.5 * ramp)
    sd = 3 * x**2 - 2 * x**3
    sdd = (6 * x - 6 * x**2) / ramp
    return s, sd, sdd


def random_trajectory(
    seed,
    duration=10.0,
    speed=1.0,
    center=Q_HOME,
    amplitude=AMPLITUDE,
    velocity_limit=VELOCITY_LIMIT,
):
    """A sum of sinusoids per joint, drawn from the seed; speed scales the frequencies."""
    rng = np.random.default_rng(seed)
    frequency = speed * rng.uniform(*FREQUENCY, (HARMONICS, NJ))
    phase = rng.uniform(0, 2 * np.pi, (HARMONICS, NJ))
    weight = rng.uniform(0.2, 1.0, (HARMONICS, NJ))
    weight *= amplitude * rng.uniform(0.5, 1.0, NJ) / weight.sum(axis=0)

    omega = 2 * np.pi * frequency
    # Shrink joints whose speed could pass 80 % of the limit.
    bound = (weight * omega).sum(axis=0)
    weight *= np.minimum(1.0, 0.8 * velocity_limit * max(speed, 1.0) / bound)

    s, sd, sdd = warped_time(np.arange(round(duration / DT)) * DT)
    angle = s[:, None, None] * omega + phase
    q = center + (weight * np.sin(angle)).sum(axis=1)
    dq = (weight * omega * np.cos(angle)).sum(axis=1)
    ddq = -(weight * omega**2 * np.sin(angle)).sum(axis=1)
    return Trajectory(q, dq * sd[:, None], ddq * sd[:, None] ** 2 + dq * sdd[:, None])


def hand_positions(q, model=None):
    """Position of the hand tip for each row of joint angles, by forward kinematics."""
    model = model or build_model()
    data = mujoco.MjData(model)
    site = model.site("tcp").id
    positions = np.empty((len(q), 3))
    for k, row in enumerate(q):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        positions[k] = data.site_xpos[site]
    return positions


def _solve_ik(model, data, q, position, rotation):
    """Joint angles that put the hand at a pose, by damped least squares from q.

    Joint 3 is held at its home value, which makes the solution unique.
    """
    site = model.site("tcp").id
    jacp, jacr = np.empty((3, NJ)), np.empty((3, NJ))
    free = [0, 1, 3, 4, 5, 6]
    q = q.copy()
    for _ in range(100):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        current = data.site_xmat[site].reshape(3, 3)
        error = np.concatenate(
            [position - data.site_xpos[site], 0.5 * np.cross(current.T, rotation.T).sum(axis=0)]
        )
        if np.linalg.norm(error) < 1e-10:
            return q
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        jac = np.vstack([jacp, jacr])[:, free]
        q[free] += jac.T @ np.linalg.solve(jac @ jac.T + 1e-8 * np.eye(6), error)
    raise RuntimeError(f"no inverse kinematics solution for {position}")


def hand_path(shape, duration=10.0, radius=0.12, period=4.0):
    """A circle or figure eight of the hand in front of the arm, hand pointing down."""
    model = build_model()
    data = mujoco.MjData(model)
    data.qpos[:] = Q_HOME
    mujoco.mj_kinematics(model, data)
    rotation = data.site("tcp").xmat.reshape(3, 3).copy()
    center = data.site("tcp").xpos.copy()

    s, _, _ = warped_time(np.arange(-1, round(duration / DT) + 1) * DT)
    angle = 2 * np.pi * s / period
    offset = np.zeros((len(angle), 3))
    if shape == "circle":
        offset[:, 0] = radius * (np.cos(angle) - 1)
        offset[:, 1] = radius * np.sin(angle)
    elif shape == "eight":
        offset[:, 1] = radius * np.sin(angle)
        offset[:, 2] = 0.5 * radius * np.sin(2 * angle)
    else:
        raise ValueError(f"unknown shape: {shape}")

    q = np.empty((len(angle), NJ))
    current = Q_HOME.copy()
    for k, position in enumerate(center + offset):
        current = _solve_ik(model, data, current, position, rotation)
        q[k] = current
    qd = (q[2:] - q[:-2]) / (2 * DT)
    qdd = (q[2:] - 2 * q[1:-1] + q[:-2]) / DT**2
    return Trajectory(q[1:-1], qd, qdd)
