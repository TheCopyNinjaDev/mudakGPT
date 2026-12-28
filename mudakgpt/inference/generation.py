import numpy as np

from ..models.gpt import Mudak
from ..nn.functional import softmax
from .kv_cache import KVCache


def generate(
    model: Mudak,
    tokens: np.ndarray,
    max_new_tokens: int,
    eos_token_id: int,
    *,
    use_cache: bool = True,
) -> np.ndarray:
    cache = KVCache(model) if use_cache and len(tokens) < model.config.max_seq_len else None
    for _ in range(max_new_tokens):
        context = tokens[-model.config.max_seq_len:]

        # Once the window slides, every remaining token has a different history.
        # All subsequent windows are full, so there is no more cache to reuse.
        if cache is not None and cache.length == model.config.max_seq_len:
            cache = None

        if cache is None:
            logits = model.forward(context)
        else:
            logits = cache.forward(context[cache.length:])
        probabilities = softmax(logits[-1])

        random_token = np.random.choice(model.config.vocab_size, p=probabilities)

        if random_token == eos_token_id:
            break

        tokens = np.append(tokens, random_token)

    return tokens
