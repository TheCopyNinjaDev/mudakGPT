import numpy as np

from .module import Module


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.weight = np.random.randn(num_embeddings, embedding_dim) * 0.02
        self.grad_weight = np.zeros_like(self.weight)

    def local_parameters(self):
        yield "weight", self.weight, self.grad_weight

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        self.token_ids = token_ids
        return self.weight[token_ids]

    def backward(self, grad_output: np.ndarray) -> None:
        np.add.at(self.grad_weight, self.token_ids, grad_output)


class PositionalEmbedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.weight = np.random.randn(num_embeddings, embedding_dim) * 0.02
        self.grad_weight = np.zeros_like(self.weight)

    def local_parameters(self):
        yield "weight", self.weight, self.grad_weight

    def forward(self, seq_len: int) -> np.ndarray:
        return self.weight[:seq_len]

    def backward(self, grad_output: np.ndarray) -> None:
        if grad_output.ndim == 3:
            grad_output = grad_output.sum(axis=0)
        self.grad_weight[:len(grad_output)] += grad_output


class RotaryEmbedding:
    """Precompute one rotation angle per position and adjacent feature pair."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        if head_dim <= 0 or head_dim % 2:
            raise ValueError("head_dim must be positive and even")
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if not np.isfinite(base) or base <= 0:
            raise ValueError("base must be positive and finite")

        frequencies = 1.0 / (base ** (np.arange(0, head_dim, 2) / head_dim))
        positions = np.arange(max_seq_len)
        angles = np.outer(positions, frequencies)
        self.cos = np.cos(angles)
        self.sin = np.sin(angles)

    def _rotate(self, x: np.ndarray, offset: int, *, inverse: bool) -> np.ndarray:
        if x.ndim < 2 or x.shape[-1] != 2 * self.cos.shape[1]:
            raise ValueError("Expected input shape (..., seq_len, head_dim)")
        end = offset + x.shape[-2]
        if offset < 0 or end > self.cos.shape[0]:
            raise ValueError("Expected offset >= 0 and offset + seq_len <= max_seq_len")

        cos = self.cos[offset:end]
        sin = self.sin[offset:end]
        if inverse:
            sin = -sin

        even = x[..., 0::2]
        odd = x[..., 1::2]
        # Preserve floating-point precision and avoid truncating integer inputs.
        dtype = x.dtype if np.issubdtype(x.dtype, np.inexact) else np.float64
        output = np.empty_like(x, dtype=dtype)
        output[..., 0::2] = even * cos - odd * sin
        output[..., 1::2] = even * sin + odd * cos
        return output

    def forward(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        return self._rotate(x, offset, inverse=False)

    def backward(self, grad_output: np.ndarray, offset: int = 0) -> np.ndarray:
        """Use the same offset as the corresponding forward call."""
        return self._rotate(grad_output, offset, inverse=True)
