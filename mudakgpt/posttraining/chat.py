"""Role markers and prompt formatting for causal chat models."""

from dataclasses import replace

import numpy as np

from ..data.tokenizer import Tokenizer
from ..models.gpt.model import Mudak, TiedLMHead
from ..nn import Embedding, Linear


def prepare_chat_model(model: Mudak, tokenizer: Tokenizer) -> tuple[Mudak, Tokenizer]:
    """Append role IDs and resize the NumPy model in place, before optimizer creation."""
    if not isinstance(model, Mudak):
        raise TypeError("Prepare the NumPy Mudak before converting it to TorchMudak")
    old_size = tokenizer.vocab_size
    if model.config.vocab_size != old_size:
        raise ValueError("Tokenizer vocabulary size does not match model")
    if tokenizer.user_token_id is not None or tokenizer.assistant_token_id is not None:
        _role_ids(tokenizer)
        return model, tokenizer

    user_id = max(tokenizer.vocab) + 1
    assistant_id = user_id + 1
    new_size = assistant_id + 1
    dim = model.config.embedding_dim
    embedding = Embedding(new_size, dim)
    embedding.weight[:old_size] = model.backbone.token_embedding.weight

    if model.config.tie_weights:
        head = TiedLMHead(embedding)
    else:
        head = Linear(dim, new_size)
        head.weight[:, :old_size] = model.lm_head.weight
    head.bias[:old_size] = model.lm_head.bias

    model.backbone.token_embedding = embedding
    model.lm_head = head
    model.config = replace(model.config, vocab_size=new_size)
    # Empty byte values make structural tokens invisible in decoded text.
    # BPE never emits these IDs because they are absent from its merge rules.
    tokenizer.vocab.update({user_id: b"", assistant_id: b""})
    tokenizer.user_token_id = user_id
    tokenizer.assistant_token_id = assistant_id
    tokenizer.vocab_size = new_size
    return model, tokenizer


def _role_ids(tokenizer: Tokenizer) -> tuple[int, int]:
    user = tokenizer.user_token_id
    assistant = tokenizer.assistant_token_id
    if user is None or assistant is None:
        raise ValueError("Call prepare_chat_model before encoding a chat")
    if (
        {user, assistant} != {tokenizer.vocab_size - 2, tokenizer.vocab_size - 1}
        or tokenizer.eos_token_id in (user, assistant)
        or tokenizer.vocab.get(user) != b""
        or tokenizer.vocab.get(assistant) != b""
    ):
        raise ValueError("Invalid chat role IDs")
    return user, assistant


def encode_prompt(tokenizer: Tokenizer, prompt: str) -> np.ndarray:
    """Encode USER, prompt bytes via BPE, EOS, ASSISTANT."""
    user, assistant = _role_ids(tokenizer)
    return np.concatenate((
        np.array([user], dtype=np.int64),
        tokenizer.encode(prompt, add_eos=True),
        np.array([assistant], dtype=np.int64),
    ))


def encode_response(tokenizer: Tokenizer, response: str) -> np.ndarray:
    """Encode response bytes via BPE followed by EOS."""
    return tokenizer.encode(response, add_eos=True)
