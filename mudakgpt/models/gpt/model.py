import numpy as np

from ...nn import Embedding, LayerNorm, Linear, Module, PositionalEmbedding, RMSNorm, RotaryEmbedding
from .block import TransformerBlock
from .config import ModelConfig


class GPTBackbone(Module):
    """Causal decoder returning a hidden vector for every input token."""

    def __init__(self, config: ModelConfig):
        if config.norm_type == "rmsnorm":
            norm_layer = RMSNorm
        elif config.norm_type == "layernorm":
            norm_layer = LayerNorm
        else:
            raise ValueError(f"Unknown normalization: {config.norm_type}")

        dim = config.embedding_dim
        self.token_embedding = Embedding(config.vocab_size, dim)
        if config.num_heads <= 0 or dim % config.num_heads:
            raise ValueError("num_heads must be positive and divide embedding_dim")
        self.position_embedding = None
        rope = None
        if config.use_rope:
            rope = RotaryEmbedding(dim // config.num_heads, config.max_seq_len)
        else:
            self.position_embedding = PositionalEmbedding(config.max_seq_len, dim)
        self.blocks = [
            TransformerBlock(
                dim, config.num_heads, config.hidden_dim, norm_layer, rope, config.ffn_type,
                num_kv_heads=config.num_kv_heads,
            )
            for _ in range(config.num_layers)
        ]
        self.final_norm = norm_layer(dim)

    def forward(self, token_ids: np.ndarray, offset: int = 0) -> np.ndarray:
        x = self.token_embedding.forward(token_ids)
        if self.position_embedding is not None:
            if offset:
                raise ValueError("Nonzero offset requires RoPE")
            x = x + self.position_embedding.forward(token_ids.shape[-1])
        for block in self.blocks:
            x = block.forward(x, offset)
        return self.final_norm.forward(x)

    def backward(self, gradient: np.ndarray) -> None:
        gradient = self.final_norm.backward(gradient)
        for block in reversed(self.blocks):
            gradient = block.backward(gradient)
        self.token_embedding.backward(gradient)
        if self.position_embedding is not None:
            self.position_embedding.backward(gradient)


class TiedLMHead(Linear):
    """Reuse Linear math with transposed views owned by the token embedding."""

    def __init__(self, embedding: Embedding):
        self.weight = embedding.weight.T
        self.grad_weight = embedding.grad_weight.T
        self.bias = np.zeros(embedding.weight.shape[0])
        self.grad_bias = np.zeros_like(self.bias)

    def local_parameters(self):
        # The embedding already registers the shared weight and gradient.
        yield "bias", self.bias, self.grad_bias


class Mudak(Module):
    """GPT decoder with a next-token prediction head."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.backbone = GPTBackbone(config)
        if config.tie_weights:
            self.lm_head = TiedLMHead(self.backbone.token_embedding)
        else:
            self.lm_head = Linear(config.embedding_dim, config.vocab_size)

    def forward(self, token_ids: np.ndarray, offset: int = 0) -> np.ndarray:
        return self.lm_head.forward(self.backbone.forward(token_ids, offset))

    def backward(self, gradient: np.ndarray) -> None:
        self.backbone.backward(self.lm_head.backward(gradient))
