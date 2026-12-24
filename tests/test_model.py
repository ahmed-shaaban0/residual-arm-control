import mujoco
import numpy as np

from residual_arm.model import (
    NJ,
    NOMINAL,
    Q_HOME,
    TRUE_ARM,
    Dynamics,
    Load,
    build_model,
    with_load,
)


def random_state(rng):
    return Q_HOME + rng.uniform(-0.5, 0.5, NJ), rng.uniform(-1, 1, NJ), rng.uniform(-3, 3, NJ)


def test_arm_has_seven_joints():
    model = build_model()
    assert model.nq == model.nv == NJ


def test_inverse_dynamics_matches_the_simulator():
    """Applying the inverse-dynamics torque gives the requested acceleration."""
    rng = np.random.default_rng(0)
    dynamics = Dynamics(with_load(NOMINAL, 2.0, (0.02, -0.03, 0.05)))
    data = mujoco.MjData(dynamics.model)
    for _ in range(20):
        q, qd, qdd = random_state(rng)
        data.qpos[:], data.qvel[:] = q, qd
        data.qfrc_applied[:] = dynamics.inverse(q, qd, qdd)
        mujoco.mj_forward(dynamics.model, data)
        np.testing.assert_allclose(data.qacc, qdd, atol=1e-8)


def test_changing_the_load_in_place_matches_a_new_model():
    rng = np.random.default_rng(1)
    changed = Dynamics()
    Load(changed.model).set(1.5, (0.03, 0.01, -0.02))
    built = Dynamics(with_load(NOMINAL, 1.5, (0.03, 0.01, -0.02)))
    for _ in range(5):
        state = random_state(rng)
        np.testing.assert_allclose(changed.inverse(*state), built.inverse(*state), atol=1e-10)


def test_true_arm_differs_from_nominal():
    state = random_state(np.random.default_rng(2))
    difference = Dynamics(TRUE_ARM).inverse(*state) - Dynamics().inverse(*state)
    assert np.abs(difference).max() > 0.1
    assert np.all(build_model(TRUE_ARM).dof_frictionloss > 0)


def test_link_masses_are_off_by_at_most_ten_percent():
    assert max(abs(s - 1) for s in TRUE_ARM.mass_scale) <= 0.1
