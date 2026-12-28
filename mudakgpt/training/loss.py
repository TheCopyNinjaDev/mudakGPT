import numpy as np

from ..nn.functional import softmax


def _active_positions(
    logits: np.ndarray, targets: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    active = np.asarray(mask, dtype=bool)
    if active.shape != targets.shape or targets.shape != logits.shape[:-1]:
        raise ValueError("mask and targets must match the leading logits dimensions")
    return active


def cross_entropy(
    logits: np.ndarray, targets: np.ndarray, mask: np.ndarray | None = None
) -> float:
    if mask is not None:
        active = _active_positions(logits, targets, mask)
        if not active.any():
            return 0.0
        selected = logits[active]
        shifted = selected - selected.max(axis=-1, keepdims=True)
        errors = np.log(np.exp(shifted).sum(axis=-1))
        errors -= shifted[np.arange(len(selected)), targets[active]]
        return float(errors.mean())


    probabilities = softmax(logits).reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    token_probabilities = probabilities[np.arange(len(targets)), targets]

    errors = -np.log(token_probabilities + 1e-12)

    return float(np.mean(errors))


def cross_entropy_backward(
    logits: np.ndarray, targets: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    if mask is not None:
        active = _active_positions(logits, targets, mask)
        gradient = np.zeros_like(logits)
        if active.any():
            gradient[active] = cross_entropy_backward(logits[active], targets[active])
        return gradient


    probabilities = softmax(logits).reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    probabilities[np.arange(len(targets)), targets] -= 1
    return probabilities.reshape(logits.shape) / targets.size
