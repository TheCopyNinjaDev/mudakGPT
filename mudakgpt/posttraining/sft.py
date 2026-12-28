"""Supervised chat fine-tuning with an assistant-only loss."""

from collections.abc import Iterator
from math import isfinite

import numpy as np

from ..data.tokenizer import Tokenizer
from ..models.gpt.model import Mudak
from ..training.clipping import clip_grad_norm
from ..training.loss import cross_entropy, cross_entropy_backward
from .chat import encode_prompt, encode_response


def iter_sft_examples(
    tokenizer: Tokenizer, messages: list[dict[str, str]], max_seq_len: int
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield fixed-length shifted windows with a boolean mask over assistant targets."""
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, (int, np.integer)) or max_seq_len < 1:
        raise ValueError("max_seq_len must be a positive integer")
    if len(messages) % 2:
        raise ValueError("Expected complete user/assistant pairs")
    for index, message in enumerate(messages):
        expected = "assistant" if index % 2 else "user"
        if not isinstance(message, dict) or message.get("role") != expected:
            raise ValueError(f"Expected {expected} at message {index}")
        if not isinstance(message.get("content"), str):
            raise ValueError(f"Expected string content at message {index}")

    eos = tokenizer.eos_token_id
    # Carry only the history that could fit in the next window.
    history = np.empty(0, dtype=np.int64)
    for user, assistant in zip(messages[::2], messages[1::2]):
        prompt = encode_prompt(tokenizer, user["content"])
        response = encode_response(tokenizer, assistant["content"])
        prefix = np.concatenate((history, prompt))
        tokens = np.concatenate((prefix, response))
        # The last prompt token is the input that predicts the first target.
        # When the pair overflows, reserve space for earlier prompt tokens too.
        chunk_size = max_seq_len
        if len(prompt) + len(response) - 1 > max_seq_len:
            context_slots = min(len(prompt) - 1, max(2, max_seq_len // 2), max_seq_len - 1)
            chunk_size = max(1, min(max_seq_len - context_slots, len(response) - 1))
        for start in range(len(prefix), len(tokens), chunk_size):
            end = min(start + chunk_size, len(tokens))
            window = tokens[max(0, end - max_seq_len - 1):end]
            length = len(window) - 1
            x = np.full(max_seq_len, eos, dtype=np.int64)
            y = np.full(max_seq_len, eos, dtype=np.int64)
            mask = np.zeros(max_seq_len, dtype=bool)
            x[:length] = window[:-1]
            y[:length] = window[1:]
            mask[length - (end - start):length] = True
            yield x, y, mask
        history = tokens[-max_seq_len:].copy()


def _numpy_batch(x, y, mask):
    x = np.asarray(x)
    y = np.asarray(y)
    active = np.asarray(mask, dtype=bool)
    _check_shapes(x, y, active)
    return x, y, active


def _check_shapes(x, y, mask):
    if x.ndim not in (1, 2) or x.shape != y.shape or x.shape != mask.shape:
        raise ValueError("x, y and mask must have the same shape (time,) or (batch, time)")


def _torch_loss(model, x, y, mask):
    import torch

    device = next(model.parameters()).device
    x = torch.as_tensor(x, dtype=torch.long, device=device)
    y = torch.as_tensor(y, dtype=torch.long, device=device)
    active = torch.as_tensor(mask, dtype=torch.bool, device=device)
    _check_shapes(x, y, active)
    if not active.any().item():
        return None
    return torch.nn.functional.cross_entropy(model(x)[active], y[active])


def sft_loss(model, x, y, mask) -> float:
    """Mean loss over active targets, without gradient computation or updates."""
    if isinstance(model, Mudak):
        x, y, active = _numpy_batch(x, y, mask)
        return cross_entropy(model.forward(x), y, active) if active.any() else 0.0

    import torch

    with torch.no_grad():
        loss = _torch_loss(model, x, y, mask)
    return loss.item() if loss is not None else 0.0


def sft_step(model, optimizer, x, y, mask, *, max_grad_norm=None) -> float:
    """Train on one window or batch and return its loss before the update."""
    if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite")
    if isinstance(model, Mudak):
        x, y, active = _numpy_batch(x, y, mask)
        model.zero_grad()
        if not active.any():
            return 0.0
        logits = model.forward(x)
        loss = cross_entropy(logits, y, active)
        model.backward(cross_entropy_backward(logits, y, active))
        if max_grad_norm is not None:
            clip_grad_norm(model.parameters(), max_grad_norm)
    else:
        import torch

        optimizer.zero_grad()
        torch_loss = _torch_loss(model, x, y, mask)
        if torch_loss is None:
            return 0.0
        torch_loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        loss = torch_loss.item()
    optimizer.step()
    return loss
