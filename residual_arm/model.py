"""The nominal arm, the true arm, and the load at the hand."""

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).with_name("panda.xml")
NJ = 7
DT = 0.002  # control period and simulation time step, seconds
TORQUE_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0])
VELOCITY_LIMIT = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
Q_HOME = np.array([0.0, -0.3, 0.0, -2.0, 0.0, 1.8, 0.8])
LOAD_RADIUS = 0.05  # the load has the inertia of a solid ball of this radius

LINKS = ("link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand")


@dataclass(frozen=True)
class ArmParams:
    """What makes the true arm differ from the nominal model."""

    load_mass: float = 0.0  # kg
    load_com: tuple = (0.0, 0.0, 0.0)  # m, in the frame at the hand tip
    mass_scale: tuple = (1.0,) * len(LINKS)
    coulomb: tuple = (0.0,) * NJ  # Nm
    viscous: tuple = (0.0,) * NJ  # Nm s/rad
    delay_steps: int = 0  # actuator delay in control periods
    noise_q: float = 0.0  # rad, standard deviation
    noise_qd: float = 0.0  # rad/s, standard deviation


NOMINAL = ArmParams()

# The fixed true arm of the experiments, without a load.
TRUE_ARM = ArmParams(
    mass_scale=(1.06, 0.93, 1.08, 0.92, 1.09, 0.91, 1.07, 1.05),
    coulomb=(1.0, 1.2, 0.8, 0.9, 0.3, 0.3, 0.2),
    viscous=(1.0, 1.0, 0.8, 0.8, 0.3, 0.2, 0.2),
    delay_steps=2,
    noise_q=1e-4,
    noise_qd=5e-3,
)


def with_load(params, mass, com=(0.0, 0.0, 0.0)):
    """Return a copy of params carrying the given load."""
    return replace(params, load_mass=float(mass), load_com=tuple(map(float, com)))


class Load:
    """Changes the load of a compiled model in place, without recompiling."""

    def __init__(self, model):
        self.model = model
        self.body = model.body("load").id
        chain = [self.body]
        while chain[-1] != 0:
            chain.append(int(model.body_parentid[chain[-1]]))
        self.chain = np.array(chain)
        # MuJoCo skips the offset of bodies whose frames coincide at compile time.
        model.body_sameframe[self.body] = 0

    def set(self, mass, com=(0.0, 0.0, 0.0)):
        """Give the load body this mass (kg) and centre of mass (m)."""
        model = self.model
        model.body_subtreemass[self.chain] += mass - model.body_mass[self.body]
        model.body_mass[self.body] = mass
        model.body_ipos[self.body] = com
        model.body_inertia[self.body] = 0.4 * mass * LOAD_RADIUS**2


def build_model(params=NOMINAL, xml=XML):
    """Compile the arm in xml and apply the parameters."""
    model = mujoco.MjModel.from_xml_path(str(xml))
    for name, scale in zip(LINKS, params.mass_scale, strict=True):
        body = model.body(name).id
        model.body_mass[body] *= scale
        model.body_inertia[body] *= scale
    Load(model).set(params.load_mass, params.load_com)
    model.dof_frictionloss[:] = params.coulomb
    model.dof_damping[:] = np.reshape(params.viscous, model.dof_damping.shape)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model


class Dynamics:
    """Inverse dynamics of one model at states given by the caller."""

    def __init__(self, params=NOMINAL, xml=XML):
        self.model = build_model(params, xml)
        self.data = mujoco.MjData(self.model)
        self.load = Load(self.model)
        self.armature = self.model.dof_armature.copy()

    def inverse(self, q, qd, qdd):
        """Torque that gives acceleration qdd at (q, qd), friction not included."""
        model, data = self.model, self.data
        data.qpos[:] = q
        data.qvel[:] = qd
        data.qacc[:] = qdd
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        torque = np.empty(NJ)
        mujoco.mj_rne(model, data, 1, torque)
        torque += self.armature * data.qacc  # mj_rne leaves out the rotor inertia
        return torque
