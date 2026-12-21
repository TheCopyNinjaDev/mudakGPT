import numpy as np

from ...nn import FeedForward, LayerNorm, Module, MultiHeadAttention, RMSNorm, RotaryEmbedding


class TransformerBlock(Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        hidden_dim: int,
        norm_layer: type[LayerNorm] | type[RMSNorm] = LayerNorm,
        rope: RotaryEmbedding | None = None,
    ):
        self.layer_norm1 = norm_layer(embedding_dim)
        self.attention = MultiHeadAttention(embedding_dim, num_heads, rope)
        self.layer_norm2 = norm_layer(embedding_dim)
        self.mlp = FeedForward(embedding_dim, hidden_dim)

    def forward(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        x1 = x + self.attention.forward(self.layer_norm1.forward(x), offset)
        return x1 + self.mlp.forward(self.layer_norm2.forward(x1))

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        g1 = self.layer_norm2.backward(self.mlp.backward(grad_output)) + grad_output
        return self.layer_norm1.backward(self.attention.backward(g1)) + g1
