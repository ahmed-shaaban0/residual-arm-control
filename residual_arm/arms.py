"""What differs between the arms: model file, limits and the posture motions swing around."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import Q_HOME, TORQUE_LIMIT, VELOCITY_LIMIT, XML
from .trajectory import AMPLITUDE


@dataclass(frozen=True, eq=False)
class Arm:
    """One seven-joint arm. Every arm has the same hand and the same load body."""

    name: str
    xml: Path
    home: np.ndarray  # rad, centre of the random motions
    amplitude: np.ndarray  # rad, largest swing per joint
    torque_limit: np.ndarray  # Nm
    velocity_limit: np.ndarray  # rad/s


PANDA = Arm("panda", XML, Q_HOME, AMPLITUDE, TORQUE_LIMIT, VELOCITY_LIMIT)

# Torque and speed limits as in the iiwa14 URDF of the Drake models repository
# (github.com/RobotLocomotion/models, iiwa_description).
IIWA = Arm(
    "iiwa14",
    Path(__file__).with_name("iiwa.xml"),
    home=np.array([0.0, 0.5, 0.0, -1.35, 0.0, 1.29, 0.8]),
    amplitude=np.array([1.2, 0.7, 1.0, 0.7, 1.2, 0.7, 1.5]),
    torque_limit=np.array([320.0, 320.0, 176.0, 176.0, 110.0, 40.0, 40.0]),
    velocity_limit=np.radians([85.0, 85.0, 100.0, 75.0, 130.0, 135.0, 135.0]),
)
