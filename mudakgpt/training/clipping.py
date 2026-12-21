from collections.abc import Iterable
from math import hypot, isfinite

import numpy as np


def clip_grad_norm(
    parameters: Iterable[tuple[np.ndarray, np.ndarray]], max_norm: float
) -> float:
    """Limit the global L2 norm in place and return the norm before clipping."""
    if not isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_grad_norm must be positive and finite")

    gradients = [grad for _, grad in parameters]
    norms = []
    for grad in gradients:
        flat = np.asarray(grad, dtype=np.float64).ravel()
        norm = float(np.linalg.norm(flat))
        if not isfinite(norm):
            # Squaring very large finite values can overflow in the fast path.
            norm = float(np.hypot.reduce(flat))
        norms.append(norm)

    total_norm = hypot(*norms)
    if not isfinite(total_norm):
        raise FloatingPointError("Non-finite gradient norm. Optimizer step cancelled.")
    if total_norm > max_norm:
        scale = max_norm / total_norm
        for grad in gradients:
            grad *= scale
    return total_norm
