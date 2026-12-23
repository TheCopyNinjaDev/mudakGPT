import numpy as np

from .embeddings import RotaryEmbedding
from .functional import causal_mask, softmax, softmax_backward
from .layers import Linear
from .module import Module


class SelfAttention(Module):
    def __init__(self, embedding_dim: int, head_dim: int, rope: RotaryEmbedding | None = None):
        self.embedding_dim = embedding_dim
        self.head_dim = head_dim
        self.rope = rope
        self.query = Linear(embedding_dim, head_dim)
        self.key = Linear(embedding_dim, head_dim)
        self.value = Linear(embedding_dim, head_dim)

    def forward(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        self.Q = self.query.forward(x)
        self.K = self.key.forward(x)
        self.V = self.value.forward(x)
        if self.rope is not None:
            self.offset = offset
            self.Q = self.rope.forward(self.Q, offset)
            self.K = self.rope.forward(self.K, offset)

        scores = self.Q @ self.K.swapaxes(-1, -2) / np.sqrt(self.head_dim)
        scores = causal_mask(scores)

        self.probabilities = softmax(scores)

        return self.probabilities @ self.V

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        grad_probabilities = (grad_output @ self.V.swapaxes(-1, -2))
        grad_V = self.probabilities.swapaxes(-1, -2) @ grad_output

        grad_scores = softmax_backward(self.probabilities, grad_probabilities)
        grad_Q = grad_scores @ self.K / np.sqrt(self.head_dim)

        grad_K = grad_scores.swapaxes(-1, -2) @ self.Q / np.sqrt(self.head_dim)

        if self.rope is not None:
            grad_Q = self.rope.backward(grad_Q, self.offset)
            grad_K = self.rope.backward(grad_K, self.offset)

        return self.value.backward(grad_V) + self.query.backward(grad_Q) + self.key.backward(grad_K)


class MultiHeadAttention(Module):
    def __init__(self, embedding_dim: int, num_heads: int, rope: RotaryEmbedding | None = None):
        if num_heads <= 0 or embedding_dim % num_heads != 0:
            raise ValueError("Invalid number of heads")

        head_dim = embedding_dim // num_heads

        self.heads = [SelfAttention(embedding_dim, head_dim, rope) for _ in range(num_heads)]

        self.output_linear = Linear(embedding_dim, embedding_dim)

    def kv_groups(self):
        """Yield query heads and their shared key/value projections in output order."""
        for head in self.heads:
            yield [head], head

    def forward(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        head_results = [head.forward(x, offset) for head in self.heads]
        result = np.concatenate(head_results, axis=-1)

        return self.output_linear.forward(result)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        gradient = self.output_linear.backward(grad_output)
        gradients = np.split(gradient, len(self.heads), axis=-1)

        result = []

        for head, grad in zip(self.heads, gradients):
            result.append(head.backward(grad))

        return np.sum(result, axis=0)
