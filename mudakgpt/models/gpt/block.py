import numpy as np

from ...nn import FeedForward, LayerNorm, Module, MultiHeadAttention, RMSNorm, RotaryEmbedding, SwiGLU
from ...nn import GroupedQueryAttention
from .config import FFNType


class TransformerBlock(Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        hidden_dim: int,
        norm_layer: type[LayerNorm] | type[RMSNorm] = LayerNorm,
        rope: RotaryEmbedding | None = None,
        ffn_type: FFNType = "gelu",
        num_kv_heads: int | None = None,
    ):
        self.layer_norm1 = norm_layer(embedding_dim)
        self.attention: MultiHeadAttention | GroupedQueryAttention
        if num_kv_heads is None or num_kv_heads == num_heads:
            self.attention = MultiHeadAttention(embedding_dim, num_heads, rope)
        else:
            self.attention = GroupedQueryAttention(embedding_dim, num_heads, num_kv_heads, rope)
        self.layer_norm2 = norm_layer(embedding_dim)
        self.mlp: FeedForward | SwiGLU
        if ffn_type == "swiglu":
            self.mlp = SwiGLU(embedding_dim, hidden_dim)
        elif ffn_type == "gelu":
            self.mlp = FeedForward(embedding_dim, hidden_dim)
        else:
            raise ValueError(f"Unknown FFN type: {ffn_type}")

    def forward(self, x: np.ndarray, offset: int = 0) -> np.ndarray:
        x1 = x + self.attention.forward(self.layer_norm1.forward(x), offset)
        return x1 + self.mlp.forward(self.layer_norm2.forward(x1))

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        g1 = self.layer_norm2.backward(self.mlp.backward(grad_output)) + grad_output
        return self.layer_norm1.backward(self.attention.backward(g1)) + g1
