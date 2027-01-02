"""The control loop and the tracking errors."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .arms import PANDA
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


class Unstable(FloatingPointError):
    """The arm left the reference by more than the allowed joint error."""


def simulate(
    controller,
    trajectory,
    arm,
    seed=0,
    change=None,
    max_error=np.inf,
    external=None,
    robot=PANDA,
):
    """Track the trajectory with the arm described by arm; the seed sets the sensor noise.

    change is an optional (time in seconds, ArmParams) pair. From that time on the arm
    has the load and the friction of the new parameters. Unstable is raised as soon as a
    joint is further than max_error (rad) from the reference. external(k, model, data)
    returns the joint torques of forces from outside at step k; the controller does not
    see them. robot is the arm that is simulated; the controller has to be built for it.
    """
    model = build_model(arm, robot.xml)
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
    hold = np.clip(data.qfrc_bias, -robot.torque_limit, robot.torque_limit).copy()

    for k in range(steps):
        if k == switch:
            new = change[1]
            load.set(new.load_mass, new.load_com)
            model.dof_frictionloss[:] = new.coulomb
            model.dof_damping[:] = np.reshape(new.viscous, model.dof_damping.shape)
        q, qd = data.qpos.copy(), data.qvel.copy()
        if not np.abs(q - trajectory.q[k]).max() <= max_error:
            raise Unstable(f"joint error above {max_error} rad after {k * DT:.2f} s")
        log.q_measured[k], log.qd_measured[k] = q + noise_q[k], qd + noise_qd[k]
        command = controller.torque(k, q + noise_q[k], qd + noise_qd[k])
        command = np.minimum(np.maximum(command, -robot.torque_limit), robot.torque_limit)
        log.q[k], log.qd[k], log.torque[k] = q, qd, command
        delayed = k - arm.delay_steps
        data.qfrc_applied[:] = log.torque[delayed] if delayed >= 0 else hold
        if external is not None:
            data.qfrc_applied[:] += external(k, model, data)
        mujoco.mj_step(model, data)

    if not np.all(np.isfinite(log.q)):
        raise FloatingPointError("the simulation diverged")
    return log


def hand_error(run, trajectory):
    """Distance of the hand from where it should be, in mm, one value per control step."""
    hand = hand_positions(run.q) - hand_positions(trajectory.q)
    return 1000 * np.linalg.norm(hand, axis=1)


def metrics(run, trajectory, distance=None):
    """Tracking errors and torque use of one motion."""
    distance = hand_error(run, trajectory) if distance is None else distance
    return {
        "hand_rms_mm": float(np.sqrt(np.mean(distance**2))),
        "hand_max_mm": float(distance.max()),
        "joint_rms_deg": float(np.degrees(np.sqrt(np.mean((run.q - trajectory.q) ** 2)))),
        "torque_rms_nm": float(np.sqrt(np.mean(run.torque**2))),
        "saturated": float(np.mean(np.any(np.abs(run.torque) >= TORQUE_LIMIT, axis=1))),
    }


def running_rms(values, window):
    """RMS of the last window values at every step (of all values so far at the start)."""
    total = np.concatenate([[0.0], np.cumsum(np.square(values))])
    end = np.arange(1, len(values) + 1)
    start = np.maximum(end - window, 0)
    return np.sqrt(np.maximum(total[end] - total[start], 0.0) / (end - start))


def recovery_time(error, reference, switch, window=50, hold=250):
    """Seconds after the change until the error is close to that of the reference run.

    The reference run has the new condition from the start. Both errors are running
    RMS values over window steps. Close means within 0.2 mm or 20 %, the larger, and
    it has to stay so for hold steps. Returns None if that never happens.
    """
    now, ref = running_rms(error, window), running_rms(reference, window)
    close = now <= ref + np.maximum(0.2, 0.2 * ref)
    run = 0
    for k in range(switch, len(close)):
        run = run + 1 if close[k] else 0
        if run == hold:
            return (k - hold + 1 - switch) * DT
    return None
