import numpy as np

from ..models.gpt import Mudak
from ..nn.functional import causal_mask, softmax


class KVCache:
    """Inference state for one growing, unbatched context."""

    def __init__(self, model: Mudak):
        self.model = model
        self.length = 0
        self.layers: list[list[tuple[np.ndarray, np.ndarray]]] = [
            [] for _ in model.backbone.blocks
        ]

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        """Process the prompt once, then exactly one new token per call."""
        if tokens.ndim != 1 or not len(tokens) or (self.length and len(tokens) != 1):
            raise ValueError("Expected a nonempty prompt, then one token per step")
        end = self.length + len(tokens)
        if end > self.model.config.max_seq_len:
            raise ValueError("KV cache exceeds max_seq_len")

        backbone = self.model.backbone
        x = backbone.token_embedding.forward(tokens)
        if backbone.position_embedding is not None:
            x = x + backbone.position_embedding.weight[self.length:end]

        for block, layer in zip(backbone.blocks, self.layers):
            x = x + self._attention(block.attention, block.layer_norm1.forward(x), layer)
            x = x + block.mlp.forward(block.layer_norm2.forward(x))

        self.length = end
        return self.model.lm_head.forward(backbone.final_norm.forward(x))

    def _attention(self, attention, x, layer):
        results = []
        end = self.length + len(x)
        for index, (heads, projections) in enumerate(attention.kv_groups()):
            key = projections.key.forward(x)
            value = projections.value.forward(x)
            rope = heads[0].rope
            if rope is not None:
                key = rope.forward(key, self.length)

            if not self.length:
                shape = (self.model.config.max_seq_len, heads[0].head_dim)
                layer.append((np.empty(shape, dtype=key.dtype), np.empty(shape, dtype=value.dtype)))
            keys, values = layer[index]
            keys[self.length:end] = key
            values[self.length:end] = value

            for head in heads:
                query = head.query.forward(x)
                if head.rope is not None:
                    query = head.rope.forward(query, self.length)
                scores = query @ keys[:end].T / np.sqrt(head.head_dim)
                # The single decode query can see every populated slot.
                if not self.length:
                    scores = causal_mask(scores)
                results.append(softmax(scores) @ values[:end])

        return attention.output_linear.forward(np.concatenate(results, axis=-1))
