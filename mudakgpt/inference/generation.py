import numpy as np
import torch

from ..models.gpt import Mudak
from ..models.gpt.torch_model import TorchMudak
from ..nn.functional import softmax
from .kv_cache import KVCache


def generate(
    model: Mudak | TorchMudak,
    tokens: np.ndarray,
    max_new_tokens: int,
    eos_token_id: int,
    *,
    use_cache: bool = True,
) -> np.ndarray:
    if isinstance(model, TorchMudak):
        return _generate_torch(model, tokens, max_new_tokens, eos_token_id, use_cache)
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


@torch.inference_mode()
def _generate_torch(model: TorchMudak, tokens, max_new_tokens, eos_token_id, use_cache):
    if max_new_tokens <= 0:
        return tokens
    window = model.config.max_seq_len
    end = len(tokens)
    ids = torch.empty(end + max_new_tokens, dtype=torch.long, device=model.device)
    ids[:end] = torch.as_tensor(tokens, dtype=torch.long, device=model.device)
    cache = model.new_cache() if use_cache and end < window else None
    offset = 0
    for _ in range(max_new_tokens):
        if cache is None:
            logits = model(ids[max(0, end - window):end])
        else:
            logits = model(ids[offset:end], offset=offset, cache=cache)
            offset = end
            if end == window:
                cache = None
        next_token = torch.multinomial(logits[-1].softmax(dim=-1), 1)
        if next_token.item() == eos_token_id:
            break
        ids[end] = next_token[0]
        end += 1
    return ids[:end].cpu().numpy()
