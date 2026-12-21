import numpy as np

from ...nn import Embedding, LayerNorm, Linear, Module, PositionalEmbedding, RMSNorm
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
        self.position_embedding = PositionalEmbedding(config.max_seq_len, dim)
        self.blocks = [
            TransformerBlock(dim, config.num_heads, config.hidden_dim, norm_layer)
            for _ in range(config.num_layers)
        ]
        self.final_norm = norm_layer(dim)

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        x = self.token_embedding.forward(token_ids)
        x = x + self.position_embedding.forward(token_ids.shape[-1])
        for block in self.blocks:
            x = block.forward(x)
        return self.final_norm.forward(x)

    def backward(self, gradient: np.ndarray) -> None:
        gradient = self.final_norm.backward(gradient)
        for block in reversed(self.blocks):
            gradient = block.backward(gradient)
        self.token_embedding.backward(gradient)
        self.position_embedding.backward(gradient)


class Mudak(Module):
    """GPT decoder with a next-token prediction head."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.backbone = GPTBackbone(config)
        self.lm_head = Linear(config.embedding_dim, config.vocab_size)

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        return self.lm_head.forward(self.backbone.forward(token_ids))

    def backward(self, gradient: np.ndarray) -> None:
        self.backbone.backward(self.lm_head.backward(gradient))
