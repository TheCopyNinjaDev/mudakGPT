"""PyTorch execution of the NumPy model, with the same named NPZ weights."""

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...nn import LayerNorm, Linear, RMSNorm, SwiGLU
from .block import TransformerBlock
from .model import Mudak


def _parameter(array: np.ndarray) -> nn.Parameter:
    return nn.Parameter(torch.tensor(array, dtype=torch.float32))


class _Linear(nn.Module):
    """Preserve mudakGPT's (input, output) layout. Pack parallel projections once."""

    def __init__(self, *layers: Linear):
        super().__init__()
        self.weight = _parameter(np.concatenate([layer.weight for layer in layers], axis=-1))
        self.bias = _parameter(np.concatenate([layer.bias for layer in layers]))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.T, self.bias)


def _norm(layer: LayerNorm | RMSNorm) -> nn.Module:
    dim = len(layer.gamma)
    if isinstance(layer, LayerNorm):
        result = nn.LayerNorm(dim, eps=layer.eps)
        result.bias = _parameter(layer.beta)
    else:
        result = nn.RMSNorm(dim, eps=layer.eps)
    result.weight = _parameter(layer.gamma)
    return result


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class _Attention(nn.Module):
    def __init__(self, layer):
        super().__init__()
        groups = list(layer.kv_groups())
        self.head_dim = layer.heads[0].head_dim
        self.num_heads = len(layer.heads)
        self.num_kv_heads = len(groups)
        kv_name = "heads" if self.num_kv_heads == self.num_heads else "shared_kv"
        projections = [(f"heads.{i}.query", head.query) for i, head in enumerate(layer.heads)]
        for kind in ("key", "value"):
            projections.extend(
                (f"{kv_name}.{i}.{kind}", getattr(kv, kind)) for i, (_, kv) in enumerate(groups)
            )
        self.projection_names = [name for name, _ in projections]
        self.qkv = _Linear(*(proj for _, proj in projections))
        self.output_linear = _Linear(layer.output_linear)

    def forward(self, x, rope, cache, offset):
        # (batch, time, projections) -> (batch, heads, time, head_dim)
        qkv = self.qkv(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        q, k, v = qkv.split((self.num_heads, self.num_kv_heads, self.num_kv_heads), dim=1)
        if rope is not None:
            q, k = _rotate(q, *rope), _rotate(k, *rope)
        if cache is not None:
            keys, values = cache
            end = offset + x.size(1)
            keys[:, :, offset:end] = k
            values[:, :, offset:end] = v
            k, v = keys[:, :, :end], values[:, :, :end]
        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        # A single incremental query can attend to every cached key.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=x.size(1) > 1)
        return self.output_linear(out.transpose(1, 2).flatten(2))


class _MLP(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.swiglu = isinstance(layer, SwiGLU)
        if self.swiglu:
            self.gate_proj = _Linear(layer.gate_proj)
            self.up_proj = _Linear(layer.up_proj)
            self.down_proj = _Linear(layer.down_proj)
        else:
            self.expanding_layer = _Linear(layer.expanding_layer)
            self.compression_layer = _Linear(layer.compression_layer)

    def forward(self, x):
        if self.swiglu:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.compression_layer(F.gelu(self.expanding_layer(x), approximate="tanh"))


class _Block(nn.Module):
    def __init__(self, block: TransformerBlock):
        super().__init__()
        self.layer_norm1 = _norm(block.layer_norm1)
        self.attention = _Attention(block.attention)
        self.layer_norm2 = _norm(block.layer_norm2)
        self.mlp = _MLP(block.mlp)

    def forward(self, x, rope, cache, offset):
        x = x + self.attention(self.layer_norm1(x), rope, cache, offset)
        return x + self.mlp(self.layer_norm2(x))


class TorchMudak(nn.Module):
    """Copy a fresh or restored Mudak to one device. Train via torch autograd."""

    def __init__(self, model: Mudak, device: str):
        super().__init__()
        self.config = model.config
        # Legacy param_N archives use NumPy's original construction order.
        self._checkpoint_order = tuple(name for name, _, _ in model.named_parameters())
        source = model.backbone
        self.backbone = nn.Module()
        self.backbone.token_embedding = nn.Embedding.from_pretrained(
            torch.tensor(source.token_embedding.weight, dtype=torch.float32), freeze=False
        )
        if source.position_embedding is not None:
            self.backbone.position_embedding = nn.Embedding.from_pretrained(
                torch.tensor(source.position_embedding.weight, dtype=torch.float32), freeze=False
            )
        elif source.blocks:
            rope = source.blocks[0].attention.heads[0].rope
            self.register_buffer("cos", torch.tensor(rope.cos, dtype=torch.float32), persistent=False)
            self.register_buffer("sin", torch.tensor(rope.sin, dtype=torch.float32), persistent=False)
        self.backbone.blocks = nn.ModuleList(_Block(block) for block in source.blocks)
        self.backbone.final_norm = _norm(source.final_norm)
        if self.config.tie_weights:
            self.lm_head = nn.Module()
            self.lm_head.bias = _parameter(model.lm_head.bias)
        else:
            self.lm_head = _Linear(model.lm_head)
        self.to(device)

    @property
    def device(self) -> torch.device:
        return self.backbone.token_embedding.weight.device

    def checkpoint_tensors(self) -> dict[str, Tensor]:
        """Expose per-head views for the existing NPZ format, including GQA."""
        tensors = dict(self.named_parameters())
        for i, block in enumerate(self.backbone.blocks):
            prefix = f"backbone.blocks.{i}.attention."
            attention = block.attention
            for kind in ("weight", "bias"):
                packed = tensors.pop(f"{prefix}qkv.{kind}")
                chunks = packed.split(attention.head_dim, dim=-1)
                for name, chunk in zip(attention.projection_names, chunks, strict=True):
                    tensors[f"{prefix}{name}.{kind}"] = chunk
        return {name: tensors[name].detach() for name in self._checkpoint_order}

    def new_cache(self) -> list[Tensor]:
        cfg = self.config
        shape = (2, 1, cfg.num_kv_heads or cfg.num_heads, cfg.max_seq_len,
                 cfg.embedding_dim // cfg.num_heads)
        return [self.backbone.token_embedding.weight.new_empty(shape) for _ in self.backbone.blocks]

    def forward(
        self, tokens: Tensor | np.ndarray, offset: int = 0, *, cache: list[Tensor] | None = None
    ) -> Tensor:
        if isinstance(tokens, np.ndarray):
            tokens = torch.as_tensor(tokens, device=self.device, dtype=torch.long)
        if tokens.ndim not in (1, 2) or not tokens.size(-1):
            raise ValueError("Expected nonempty token IDs shaped (time,) or (batch, time)")
        unbatched = tokens.ndim == 1
        if unbatched:
            tokens = tokens.unsqueeze(0)
        end = offset + tokens.size(1)
        if offset < 0 or end > self.config.max_seq_len:
            raise ValueError("Expected offset >= 0 and offset + seq_len <= max_seq_len")
        if cache is None and offset and not self.config.use_rope:
            raise ValueError("Nonzero offset requires RoPE")
        if cache is not None and (not unbatched or (offset and tokens.size(1) != 1)):
            raise ValueError("Expected an unbatched prompt, then one token per step")
        x = self.backbone.token_embedding(tokens)
        rope = None
        if not self.config.use_rope:
            x = x + self.backbone.position_embedding.weight[offset:end]
        elif self.backbone.blocks:
            rope = self.cos[offset:end], self.sin[offset:end]
        for i, block in enumerate(self.backbone.blocks):
            x = block(x, rope, None if cache is None else cache[i], offset)
        x = self.backbone.final_norm(x)
        if self.config.tie_weights:
            logits = F.linear(x, self.backbone.token_embedding.weight, self.lm_head.bias)
        else:
            logits = self.lm_head(x)
        return logits.squeeze(0) if unbatched else logits
