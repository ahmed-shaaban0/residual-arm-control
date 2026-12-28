"""An ensemble of small neural networks, trained together with Adam.

The members differ in their starting weights and in the order of the training data.
Each has two tanh layers and a linear last layer.
"""

from dataclasses import dataclass

import numpy as np

MIN_STD = 0.05  # floor for the normalisation, so that a constant column does no harm


@dataclass(frozen=True)
class NetworkSettings:
    width: int = 64
    weight_decay: float = 1e-2
    steps: int = 3000
    batch: int = 128
    rate: float = 3e-3  # learning rate at the start, lowered to zero along a cosine


def _forward(weights, x):
    """Outputs and hidden activations; x has shape (members or 1, rows, inputs)."""
    w1, b1, w2, b2, w3, b3 = weights
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h2 @ w3 + b3, h1, h2


class Ensemble:
    def __init__(self, inputs, targets, settings=None, members=5, seed=0):
        self.x_mean, self.x_std = inputs.mean(axis=0), np.maximum(inputs.std(axis=0), MIN_STD)
        self.y_mean, self.y_std = targets.mean(axis=0), np.maximum(targets.std(axis=0), MIN_STD)
        x = (inputs - self.x_mean) / self.x_std
        y = (targets - self.y_mean) / self.y_std
        rng = np.random.default_rng(seed)
        self.weights = self._train(x, y, settings or NetworkSettings(), members, rng)

    def _train(self, x, y, settings, members, rng):
        sizes = [x.shape[1], settings.width, settings.width, y.shape[1]]
        weights = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
            weights.append(rng.standard_normal((members, n_in, n_out)) / np.sqrt(n_in))
            weights.append(np.zeros((members, 1, n_out)))

        first = [np.zeros_like(w) for w in weights]
        second = [np.zeros_like(w) for w in weights]
        batch = min(settings.batch, len(x))
        order = np.empty((members, 0), dtype=int)
        for step in range(1, settings.steps + 1):
            if order.shape[1] < batch:
                order = np.array([rng.permutation(len(x)) for _ in range(members)])
            index, order = order[:, :batch], order[:, batch:]
            inputs = x[index]
            out, h1, h2 = _forward(weights, inputs)

            # Gradient of half the squared error, summed over outputs and averaged over rows.
            d3 = (out - y[index]) / batch
            d2 = (d3 @ weights[4].transpose(0, 2, 1)) * (1 - h2**2)
            d1 = (d2 @ weights[2].transpose(0, 2, 1)) * (1 - h1**2)
            grads = []
            for below, delta in ((inputs, d1), (h1, d2), (h2, d3)):
                grads.append(below.transpose(0, 2, 1) @ delta)
                grads.append(delta.sum(axis=1, keepdims=True))

            rate = settings.rate * 0.5 * (1 + np.cos(np.pi * step / settings.steps))
            for i, grad in enumerate(grads):
                first[i] = 0.9 * first[i] + 0.1 * grad
                second[i] = 0.999 * second[i] + 0.001 * grad**2
                scaled = first[i] / (1 - 0.9**step)
                scaled /= np.sqrt(second[i] / (1 - 0.999**step)) + 1e-8
                decay = settings.weight_decay * weights[i] if i % 2 == 0 else 0.0
                weights[i] -= rate * (scaled + decay)
        return weights

    def normalise(self, inputs):
        return (inputs - self.x_mean) / self.x_std

    def predict(self, inputs):
        """Mean torque and disagreement of the members, for rows of inputs.

        The disagreement is the standard deviation between members in units of the
        spread of the training targets, root mean square over the joints.
        """
        out = _forward(self.weights, self.normalise(np.atleast_2d(inputs))[None])[0]
        mean = out.mean(axis=0)
        disagreement = np.sqrt(np.mean((out - mean) ** 2, axis=(0, 2)))
        return self.y_mean + self.y_std * mean, disagreement

    def mean(self, x):
        """Mean torque for one input, the same as predict() gives but faster."""
        hidden = self.normalise(x)[None, None]
        out = _forward(self.weights, hidden)[0][:, 0]
        return self.y_mean + self.y_std * (out.sum(axis=0) / len(out))

    def member(self, inputs, index=0):
        """Prediction of one member."""
        weights = [w[index] for w in self.weights]
        return self.y_mean + self.y_std * _forward(weights, self.normalise(inputs))[0]

    def features(self, x, index=0):
        """Last hidden layer of one member and a constant, for one input."""
        w1, b1, w2, b2 = (w[index] for w in self.weights[:4])
        h = np.tanh(np.tanh(self.normalise(x) @ w1 + b1[0]) @ w2 + b2[0])
        return np.append(h, 1.0)

    def last_layer(self, index=0):
        """Weights of the last layer, one row per feature, in the order of features()."""
        return np.vstack([self.weights[4][index], self.weights[5][index]])
