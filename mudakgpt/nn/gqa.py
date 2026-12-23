import numpy as np

from .embeddings import RotaryEmbedding
from .functional import causal_mask, softmax, softmax_backward
from .layers import Linear
from .module import Module


class QueryHead(Module):
    def __init__(self, embedding_dim: int, head_dim: int, rope: RotaryEmbedding | None):
        self.head_dim = head_dim
        self.rope = rope
        self.query = Linear(embedding_dim, head_dim)


class SharedKV(Module):
    def __init__(self, embedding_dim: int, head_dim: int):
        self.key = Linear(embedding_dim, head_dim)
        self.value = Linear(embedding_dim, head_dim)


class GroupedQueryAttention(Module):
    """Consecutive query heads share one key and one value projection."""

    def __init__(
        self, embedding_dim: int, num_heads: int, num_kv_heads: int,
        rope: RotaryEmbedding | None = None,
    ):
        if num_heads <= 0 or embedding_dim % num_heads:
            raise ValueError("num_heads must be positive and divide embedding_dim")
        if not isinstance(num_kv_heads, int) or num_kv_heads <= 0 or num_heads % num_kv_heads:
            raise ValueError("num_kv_heads must be positive and divide num_heads")

        head_dim = embedding_dim // num_heads
        self.group_size = num_heads // num_kv_heads
        self.rope = rope
        self.scale = np.sqrt(head_dim)
        self.heads = [QueryHead(embedding_dim, head_dim, rope) for _ in range(num_heads)]
        self.shared_kv = [SharedKV(embedding_dim, head_dim) for _ in range(num_kv_heads)]
        self.output_linear = Linear(embedding_dim, embedding_dim)

    def kv_groups(self):
        for i, kv in enumerate(self.shared_kv):
            start = i * self.group_size
            yield self.heads[start:start + self.group_size], kv

    def forward(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        self.offset = offset
        outputs = []
        for heads, kv in self.kv_groups():
            kv.K = kv.key.forward(x)
            kv.V = kv.value.forward(x)
            if self.rope is not None:
                kv.K = self.rope.forward(kv.K, offset)

            for head in heads:
                head.Q = head.query.forward(x)
                if head.rope is not None:
                    head.Q = head.rope.forward(head.Q, offset)
                scores = head.Q @ kv.K.swapaxes(-1, -2) / self.scale
                head.probabilities = softmax(causal_mask(scores))
                outputs.append(head.probabilities @ kv.V)

        return self.output_linear.forward(np.concatenate(outputs, axis=-1))

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        gradient = self.output_linear.backward(grad_output)
        head_grads = iter(np.split(gradient, len(self.heads), axis=-1))
        grad_input = np.zeros_like(gradient)

        for heads, kv in self.kv_groups():
            grad_K = np.zeros_like(kv.K)
            grad_V = np.zeros_like(kv.V)
            for head in heads:
                grad = next(head_grads)
                grad_V += head.probabilities.swapaxes(-1, -2) @ grad
                grad_probs = grad @ kv.V.swapaxes(-1, -2)
                grad_scores = softmax_backward(head.probabilities, grad_probs) / self.scale
                grad_K += grad_scores.swapaxes(-1, -2) @ head.Q
                grad_Q = grad_scores @ kv.K
                if head.rope is not None:
                    grad_Q = head.rope.backward(grad_Q, self.offset)
                grad_input += head.query.backward(grad_Q)

            # Each shared projection receives the sum from all queries in this group.
            if self.rope is not None:
                grad_K = self.rope.backward(grad_K, self.offset)
            grad_input += kv.key.backward(grad_K)
            grad_input += kv.value.backward(grad_V)

        return grad_input
