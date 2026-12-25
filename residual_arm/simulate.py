"""The control loop and the tracking errors."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .model import DT, NJ, TORQUE_LIMIT, Load, build_model
from .trajectory import hand_positions


@dataclass
class Run:
    """What happened in one motion, one row per control step."""

    q: np.ndarray  # true joint angles
    qd: np.ndarray
    torque: np.ndarray  # commanded torque after the limit
    q_measured: np.ndarray  # what the controller saw
    qd_measured: np.ndarray


def simulate(controller, trajectory, arm, seed=0, change=None):
    """Track the trajectory with the arm described by arm; the seed sets the sensor noise.

    change is an optional (time in seconds, ArmParams) pair. From that time on the arm
    has the load and the friction of the new parameters.
    """
    model = build_model(arm)
    load = Load(model)
    switch = -1 if change is None else round(change[0] / DT)
    data = mujoco.MjData(model)
    steps = len(trajectory)
    rng = np.random.default_rng(seed)
    noise_q = arm.noise_q * rng.standard_normal((steps, NJ))
    noise_qd = arm.noise_qd * rng.standard_normal((steps, NJ))

    data.qpos[:] = trajectory.q[0]
    data.qvel[:] = trajectory.qd[0]
    controller.reset(trajectory)

    log = Run(*(np.empty((steps, NJ)) for _ in range(5)))
    # Until the first command arrives, the motors hold the arm against gravity.
    mujoco.mj_forward(model, data)
    hold = np.clip(data.qfrc_bias, -TORQUE_LIMIT, TORQUE_LIMIT).copy()

    for k in range(steps):
        if k == switch:
            new = change[1]
            load.set(new.load_mass, new.load_com)
            model.dof_frictionloss[:] = new.coulomb
            model.dof_damping[:] = np.reshape(new.viscous, model.dof_damping.shape)
        q, qd = data.qpos.copy(), data.qvel.copy()
        log.q_measured[k], log.qd_measured[k] = q + noise_q[k], qd + noise_qd[k]
        command = controller.torque(k, q + noise_q[k], qd + noise_qd[k])
        command = np.minimum(np.maximum(command, -TORQUE_LIMIT), TORQUE_LIMIT)
        log.q[k], log.qd[k], log.torque[k] = q, qd, command
        delayed = k - arm.delay_steps
        data.qfrc_applied[:] = log.torque[delayed] if delayed >= 0 else hold
        mujoco.mj_step(model, data)

    if not np.all(np.isfinite(log.q)):
        raise FloatingPointError("the simulation diverged")
    return log


def metrics(run, trajectory):
    """Tracking errors and torque use of one motion."""
    hand = hand_positions(run.q) - hand_positions(trajectory.q)
    distance = 1000 * np.linalg.norm(hand, axis=1)
    return {
        "hand_rms_mm": float(np.sqrt(np.mean(distance**2))),
        "hand_max_mm": float(distance.max()),
        "joint_rms_deg": float(np.degrees(np.sqrt(np.mean((run.q - trajectory.q) ** 2)))),
        "torque_rms_nm": float(np.sqrt(np.mean(run.torque**2))),
        "saturated": float(np.mean(np.any(np.abs(run.torque) >= TORQUE_LIMIT, axis=1))),
    }
