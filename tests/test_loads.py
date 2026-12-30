import numpy as np

from residual_arm import meta
from residual_arm.controllers import ComputedTorque
from residual_arm.model import LOAD_RADIUS, NOMINAL, Q_HOME, Dynamics, with_load
from residual_arm.physics import (
    Filter,
    FilterSettings,
    InertialRegressor,
    PhysicsController,
    true_parameters,
)
from residual_arm.simulate import simulate
from residual_arm.trajectory import random_trajectory


def test_regressor_gives_the_torque_of_the_load():
    rng = np.random.default_rng(0)
    nominal = Dynamics()
    regressor = InertialRegressor(nominal)
    for _ in range(5):
        mass, com = rng.uniform(0.5, 4.0), rng.uniform(-0.08, 0.08, 3)
        q = Q_HOME + rng.uniform(-0.5, 0.5, 7)
        qd, qdd = rng.uniform(-2, 2, 7), rng.uniform(-5, 5, 7)
        loaded = Dynamics(with_load(NOMINAL, mass, com)).inverse(q, qd, qdd)
        missing = loaded - nominal.inverse(q, qd, qdd)
        predicted = regressor(qd, qdd) @ true_parameters(mass, com, LOAD_RADIUS)
        assert np.allclose(predicted, missing, atol=1e-8)


def test_filter_recovers_constant_unknowns():
    rng = np.random.default_rng(1)
    settings = FilterSettings(load_memory=100.0, offset_memory=100.0)
    kalman = Filter(settings, network=False)
    truth = rng.normal(0, 0.1, 17)
    for _ in range(500):
        matrix = 100 * rng.normal(size=(7, 17))  # far above the assumed noise
        kalman.update(matrix, matrix @ truth)
    assert np.allclose(kalman.mean, truth, atol=0.02)


def test_physics_controller_learns_a_load():
    motion = random_trajectory(3, 3.0)
    arm = with_load(NOMINAL, 2.0, (0.02, -0.01, 0.05))
    errors = [
        np.abs(simulate(controller, motion, arm).q - motion.q)[500:].mean()
        for controller in (ComputedTorque(40), PhysicsController(40, 0, FilterSettings()))
    ]
    assert errors[1] < 0.2 * errors[0]


def test_outer_loop_gradients_match_differences():
    rng = np.random.default_rng(2)
    weights = [rng.normal(size=(3, 4)), rng.normal(size=4), rng.normal(size=(4, 4))]
    weights.append(rng.normal(size=4))
    start = rng.normal(size=(5, 2))
    data = [rng.normal(size=(2, 3, n)) for n in (3, 2, 3, 2)]

    def loss():
        return meta.loss_and_gradients(weights, start, -0.5, *data)[0]

    _, grads, grad_start, grad_prior = meta.loss_and_gradients(weights, start, -0.5, *data)
    for array, grad in zip([*weights, start], [*grads, grad_start], strict=True):
        index = tuple(0 for _ in array.shape)
        old = array[index]
        array[index] = old + 1e-6
        up = loss()
        array[index] = old - 1e-6
        down = loss()
        array[index] = old
        assert np.isclose(grad[index], (up - down) / 2e-6, rtol=1e-4, atol=1e-8)
    up = meta.loss_and_gradients(weights, start, -0.5 + 1e-6, *data)[0]
    down = meta.loss_and_gradients(weights, start, -0.5 - 1e-6, *data)[0]
    assert np.isclose(grad_prior, (up - down) / 2e-6, rtol=1e-4, atol=1e-8)


def test_outer_loop_learns_a_task_family():
    """Targets are a shared function of the input, scaled differently in every motion."""
    rng = np.random.default_rng(3)
    motions = []
    for _ in range(20):
        x = rng.uniform(-1, 1, (60, 2))
        motions.append((x, rng.uniform(-2, 2) * np.sin(2 * x[:, :1])))
    short = meta.MetaSettings(width=16, support=8, query=8, steps=1)
    long = meta.MetaSettings(width=16, support=8, query=8, steps=400, rate=1e-2)
    losses = []
    for settings in (short, long):
        model = meta.train(motions, settings)
        x, y = motions[0]
        features = np.array([model.features(row) for row in x])
        target = (y - model.y_mean) / model.y_std
        a = features[:8].T @ features[:8] + np.eye(features.shape[1])
        last = np.linalg.solve(a, features[:8].T @ target[:8] + model.last_layer())
        losses.append(np.mean((features[8:] @ last - target[8:]) ** 2))
    assert losses[1] < 0.3 * losses[0]
