from dataclasses import dataclass, field
from typing import Literal

FFNType = Literal["gelu", "swiglu"]
NormType = Literal["layernorm", "rmsnorm"]


@dataclass
class ModelConfig:
    vocab_size: int
    embedding_dim: int
    max_seq_len: int
    num_heads: int
    hidden_dim: int
    num_layers: int
    num_kv_heads: int | None = field(default=None, kw_only=True)
    norm_type: NormType = "layernorm"
    use_rope: bool = True
    ffn_type: FFNType = "gelu"


def mudak_v1_config(
    vocab_size: int,
    *,
    norm_type: NormType = "layernorm",
    num_kv_heads: int | None = None,
    use_rope: bool = True,
    ffn_type: FFNType = "gelu",
) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        embedding_dim=32,
        max_seq_len=64,
        num_heads=4,
        num_kv_heads=num_kv_heads,
        # Match the two GELU projections with three narrower SwiGLU projections.
        hidden_dim=85 if ffn_type == "swiglu" else 128,
        ffn_type=ffn_type,
        num_layers=2,
        norm_type=norm_type,
        use_rope=use_rope,
    )
