import numpy as np

from ..nn.functional import softmax


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    probabilities = softmax(logits).reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    token_probabilities = probabilities[np.arange(len(targets)), targets]

    errors = -np.log(token_probabilities + 1e-12)

    return float(np.mean(errors))


def cross_entropy_backward(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    probabilities = softmax(logits).reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    probabilities[np.arange(len(targets)), targets] -= 1
    return probabilities.reshape(logits.shape) / targets.size
