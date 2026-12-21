import numpy as np

from .loss import cross_entropy, cross_entropy_backward
from .trainer import Trainable


def gradient_check(
    model: Trainable,
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-5
):
    model.zero_grad()
    logits = model.forward(x)
    model.backward(cross_entropy_backward(logits, y))

    errors = []

    for parameter, gradient in model.parameters():
        for index in np.ndindex(parameter.shape):
            original = parameter[index]

            parameter[index] = original + eps
            loss_plus = cross_entropy(model.forward(x), y)

            parameter[index] = original - eps
            loss_minus = cross_entropy(model.forward(x), y)

            parameter[index] = original

            numerical = (loss_plus - loss_minus) / (2 * eps)

            analytical = gradient[index]

            error = abs(numerical - analytical)
            errors.append(error)

    print("Checked parameters:", len(errors))
    print("Mean error:", np.mean(errors))
    print("Max error:", np.max(errors))
