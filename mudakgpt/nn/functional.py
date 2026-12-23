import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def softmax_backward(probabilities: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
    return probabilities * (grad_output - np.sum(grad_output * probabilities, axis=-1, keepdims=True))


def causal_mask(x: np.ndarray) -> np.ndarray:
    mask = np.triu(np.ones(x.shape[-2:], dtype=bool), k=1)
    return np.where(mask, -np.inf, x)


def gelu(x: np.ndarray) -> np.ndarray:
    return x / 2 * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def gelu_backward(x: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
    u = np.sqrt(2/np.pi) * (x + 0.044715 * x**3)
    t = np.tanh(u)

    derivative = (1 + t) / 2 + x/2 * (1-t**2)*np.sqrt(2/np.pi)*(1 + 3 * 0.044715 * x**2)

    return grad_output * derivative


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Keep the exponent non-positive on both sides of zero.
    z = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0, z) / (1.0 + z)


def silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def silu_backward(x: np.ndarray, grad_output: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return grad_output * (s + x * s * (1 - s))
