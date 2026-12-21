import numpy as np

from .module import Module


class Linear(Module):
    def __init__(self, input_dim: int, output_dim: int):
        self.weight = np.random.randn(input_dim, output_dim) / np.sqrt(input_dim)
        self.bias = np.zeros(output_dim)
        self.grad_weight = np.zeros_like(self.weight)
        self.grad_bias = np.zeros_like(self.bias)

    def local_parameters(self):
        yield "weight", self.weight, self.grad_weight
        yield "bias", self.bias, self.grad_bias

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.weight + self.bias

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        self.grad_weight[:] = self.x.T @ grad_output
        self.grad_bias[:] = np.sum(grad_output, axis=0)

        return grad_output @ self.weight.T


class LayerNorm(Module):
    def __init__(self, embedding_dim: int, eps: float = 1e-5):
        self.eps = eps
        self.gamma = np.ones(embedding_dim)
        self.beta = np.zeros(embedding_dim)
        self.grad_gamma = np.zeros_like(self.gamma)
        self.grad_beta = np.zeros_like(self.beta)

    def local_parameters(self):
        yield "weight", self.gamma, self.grad_gamma
        yield "bias", self.beta, self.grad_beta

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mean = np.mean(x, axis=-1, keepdims=True)
        self.var = np.var(x, axis=-1, keepdims=True)

        self.std = np.sqrt(self.var + self.eps)
        self.x_norm = (x - self.mean) / self.std

        return self.gamma * self.x_norm + self.beta

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        self.grad_gamma[:] = np.sum(grad_output * self.x_norm, axis=0)
        self.grad_beta[:] = np.sum(grad_output, axis=0)

        grad_input = grad_output * self.gamma

        return 1 / self.std * (grad_input - np.mean(grad_input, axis=-1, keepdims=True) - self.x_norm * np.mean(grad_input * self.x_norm, axis=-1, keepdims=True))
