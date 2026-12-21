from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    embedding_dim: int
    max_seq_len: int
    num_heads: int
    hidden_dim: int
    num_layers: int


def mudak_v1_config(vocab_size: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        embedding_dim=32,
        max_seq_len=64,
        num_heads=4,
        hidden_dim=128,
        num_layers=2,
    )
