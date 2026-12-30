"""Features trained for a fast last layer, by an outer loop over short pieces of motion.

One task is a piece of one motion, so it has one load and one friction. The last layer is
solved in closed form on its first samples (the support) and the error on the following
samples (the query) trains the features, the starting weights of the last layer and the
strength of the prior. The idea is that of Harrison et al. (2018) and O'Connell et al.
(2022), in a simple form.
"""

from dataclasses import dataclass

import numpy as np

from .network import MIN_STD, Ensemble


@dataclass(frozen=True)
class MetaSettings:
    width: int = 64
    support: int = 8  # samples that fit the last layer
    query: int = 8  # samples right after them that judge it
    weight_decay: float = 1e-4
    steps: int = 1000
    batch: int = 32  # tasks per step
    rate: float = 3e-3


def _features(weights, x):
    """Last hidden layer and a constant, and the hidden activations."""
    w1, b1, w2, b2 = weights
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return np.concatenate([h2, np.ones((*h2.shape[:-1], 1))], axis=-1), h1, h2


def loss_and_gradients(weights, start, log_prior, xs, ys, xq, yq):
    """Query error after solving the last layer on the support, and its gradients.

    xs, ys and xq, yq have shape (tasks, samples, columns). Returns the loss, the
    gradients of the four hidden weights, of the starting last layer and of log_prior.
    """
    tasks, support = xs.shape[:2]
    x = np.concatenate([xs, xq], axis=1).reshape(-1, xs.shape[2])
    phi, h1, h2 = _features(weights, x)
    phi3 = phi.reshape(tasks, -1, phi.shape[1])
    ps, pq = phi3[:, :support], phi3[:, support:]
    prior = np.exp(log_prior)
    matrix = ps.transpose(0, 2, 1) @ ps + prior * np.eye(phi.shape[1])
    last = np.linalg.solve(matrix, ps.transpose(0, 2, 1) @ ys + prior * start)
    error = pq @ last - yq
    count = tasks * xq.shape[1]
    loss = 0.5 * np.sum(error**2) / count

    z = np.linalg.solve(matrix, pq.transpose(0, 2, 1) @ error / count)
    grad_ps = (ys - ps @ last) @ z.transpose(0, 2, 1) - (ps @ z) @ last.transpose(0, 2, 1)
    grad_pq = error @ last.transpose(0, 2, 1) / count
    grad_start = prior * z.sum(axis=0)
    grad_log_prior = prior * np.sum(z * (start - last))

    grad_phi = np.concatenate([grad_ps, grad_pq], axis=1).reshape(len(x), -1)
    d2 = grad_phi[:, :-1] * (1 - h2**2)
    d1 = (d2 @ weights[2].T) * (1 - h1**2)
    grads = [x.T @ d1, d1.sum(axis=0), h1.T @ d2, d2.sum(axis=0)]
    return loss, grads, grad_start, grad_log_prior


def train(motions, settings, seed=0):
    """An Ensemble of one network whose features were trained by the outer loop.

    motions holds (inputs, targets) of each training motion, samples in time order.
    """
    inputs, targets = (np.concatenate(part) for part in zip(*motions, strict=True))
    model = Ensemble.__new__(Ensemble)
    model.x_mean, model.x_std = inputs.mean(axis=0), np.maximum(inputs.std(axis=0), MIN_STD)
    model.y_mean, model.y_std = targets.mean(axis=0), np.maximum(targets.std(axis=0), MIN_STD)
    x = (inputs - model.x_mean) / model.x_std
    y = (targets - model.y_mean) / model.y_std

    # First sample of every task that stays inside one motion.
    length = settings.support + settings.query
    starts, first = [], 0
    for part, _ in motions:
        starts.extend(range(first, first + len(part) - length + 1))
        first += len(part)
    starts = np.array(starts)

    rng = np.random.default_rng(seed)
    width = settings.width
    params = [
        rng.standard_normal((x.shape[1], width)) / np.sqrt(x.shape[1]),
        np.zeros(width),
        rng.standard_normal((width, width)) / np.sqrt(width),
        np.zeros(width),
        np.zeros((width + 1, y.shape[1])),
        np.zeros(1),  # log of the prior precision
    ]
    mean = [np.zeros_like(p) for p in params]
    square = [np.zeros_like(p) for p in params]
    for step in range(1, settings.steps + 1):
        index = rng.choice(starts, settings.batch)[:, None] + np.arange(length)
        xs, ys = x[index], y[index]
        cut = settings.support
        _, grads, grad_start, grad_prior = loss_and_gradients(
            params[:4], params[4], params[5][0], xs[:, :cut], ys[:, :cut], xs[:, cut:], ys[:, cut:]
        )
        rate = settings.rate * 0.5 * (1 + np.cos(np.pi * step / settings.steps))
        for i, grad in enumerate([*grads, grad_start, np.array([grad_prior])]):
            mean[i] = 0.9 * mean[i] + 0.1 * grad
            square[i] = 0.999 * square[i] + 0.001 * grad**2
            scaled = mean[i] / (1 - 0.9**step)
            scaled /= np.sqrt(square[i] / (1 - 0.999**step)) + 1e-8
            decay = settings.weight_decay * params[i] if i in (0, 2) else 0.0
            params[i] -= rate * (scaled + decay)
        # The prior is kept in a range where the solve stays well conditioned.
        params[5] = np.clip(params[5], np.log(1e-4), np.log(1e3))

    w1, b1, w2, b2, start, _ = params
    model.weights = [w1[None], b1[None, None], w2[None], b2[None, None]]
    model.weights += [start[None, :-1], start[None, None, -1]]
    return model
