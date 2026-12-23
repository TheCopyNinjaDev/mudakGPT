import numpy as np

from .functional import gelu, gelu_backward, silu, silu_backward
from .layers import Linear
from .module import Module


class FeedForward(Module):
    def __init__(self, embedding_dim: int, hidden_dim: int):
        self.expanding_layer = Linear(embedding_dim, hidden_dim)
        self.compression_layer = Linear(hidden_dim, embedding_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.gelu_input = self.expanding_layer.forward(x)
        return self.compression_layer.forward(gelu(self.gelu_input))

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return self.expanding_layer.backward(gelu_backward(self.gelu_input, self.compression_layer.backward(grad_output)))


class SwiGLU(Module):
    def __init__(self, embedding_dim: int, hidden_dim: int):
        self.gate_proj = Linear(embedding_dim, hidden_dim)
        self.up_proj = Linear(embedding_dim, hidden_dim)
        self.down_proj = Linear(hidden_dim, embedding_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.gate_input = self.gate_proj.forward(x)
        self.gate = silu(self.gate_input)
        self.up = self.up_proj.forward(x)
        return self.down_proj.forward(self.gate * self.up)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_product = self.down_proj.backward(grad_output)
        grad_gate = silu_backward(self.gate_input, grad_product * self.up)
        return self.gate_proj.backward(grad_gate) + self.up_proj.backward(grad_product * self.gate)
