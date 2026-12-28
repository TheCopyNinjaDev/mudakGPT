from math import isfinite
from numbers import Integral

import numpy as np

from ..nn.module import Module
from ..training.clipping import clip_grad_norm


def _collect(prompt, sample, decode, reward_fn, eos, limit, count):
    responses = []
    rewards = []
    for _ in range(count):
        tokens = []
        for _ in range(limit):
            token = sample(prompt + tokens)
            tokens.append(token)
            if token == eos:
                break
        visible = tokens[:-1] if tokens[-1] == eos else tokens
        reward = float(reward_fn(decode(np.asarray(visible, dtype=np.int64))))
        if not isfinite(reward):
            raise ValueError("reward_fn must return finite rewards")
        responses.append(tokens)
        rewards.append(reward)

    rewards = np.asarray(rewards)
    # The baseline for a response depends only on other independent samples.
    # Divide before summing to avoid overflow for large finite rewards.
    mean = float(np.sum(rewards / count))
    advantages = rewards.copy()
    if count > 1:
        scaled = rewards / (count - 1)
        for i in range(count):
            others = np.arange(count) != i
            advantages[i] = np.sum(scaled[i] - scaled[others])
    if not np.all(np.isfinite(advantages)):
        raise FloatingPointError("Non-finite advantage. Optimizer step cancelled.")
    return responses, mean, advantages


def _numpy_log_probs(logits):
    if not np.all(np.isfinite(logits)):
        raise FloatingPointError("Non-finite policy logits")
    logits = logits.astype(np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def _numpy_step(model, optimizer, prompt, allowed, collect, max_norm):
    def sample(prefix):
        logits = model.forward(np.asarray(prefix, dtype=np.int64))[-1, allowed]
        return int(np.random.choice(allowed, p=np.exp(_numpy_log_probs(logits))))

    responses, mean, advantages = collect(sample)
    model.zero_grad()
    if not np.any(advantages):
        return _metrics(responses, 0.0, mean, 0.0, updated=0)
    loss = 0.0
    for tokens, advantage in zip(responses, advantages, strict=True):
        logits = model.forward(np.asarray(prompt + tokens[:-1], dtype=np.int64))
        rows = np.arange(len(prompt) - 1, len(logits))
        log_probs = _numpy_log_probs(logits[rows[:, None], allowed])
        actions = np.searchsorted(allowed, tokens)
        positions = np.arange(len(tokens))
        scale = float(advantage) / len(responses)
        loss -= scale * float(log_probs[positions, actions].sum())
        grad = np.exp(log_probs)
        grad[positions, actions] -= 1
        dlogits = np.zeros_like(logits)
        dlogits[rows[:, None], allowed] = grad * scale
        model.backward(dlogits)
    _check_loss(loss)
    norm = clip_grad_norm(model.parameters(), max_norm if max_norm is not None else np.finfo(float).max)
    optimizer.step()
    return _metrics(responses, loss, mean, norm, updated=1)


def _torch_step(model, optimizer, prompt, allowed, collect, max_norm):
    import torch

    device = next(model.parameters()).device
    allowed = torch.as_tensor(allowed, device=device, dtype=torch.long)

    def log_probs(prefix, start):
        ids = torch.tensor(prefix, device=device, dtype=torch.long)
        logits = model(ids)[start:].index_select(-1, allowed)
        return logits.log_softmax(dim=-1, dtype=torch.float32 if logits.element_size() < 4 else logits.dtype)

    def sample(prefix):
        probs = log_probs(prefix, -1).exp()
        if not torch.isfinite(probs).all():
            raise FloatingPointError("Non-finite policy probabilities")
        return int(allowed[torch.multinomial(probs[0], 1)].item())

    with torch.no_grad():
        responses, mean, advantages = collect(sample)

    optimizer.zero_grad(set_to_none=True)
    if not np.any(advantages):
        return _metrics(responses, 0.0, mean, 0.0, updated=0)
    loss = 0.0
    with torch.enable_grad():
        for tokens, advantage in zip(responses, advantages, strict=True):
            logp = log_probs(prompt + tokens[:-1], len(prompt) - 1)
            actions = torch.searchsorted(allowed, torch.tensor(tokens, device=device))
            term = -(float(advantage) / len(responses)) * logp.gather(1, actions[:, None]).sum()
            value = float(term.detach().item())
            _check_loss(value)
            term.backward()
            loss += value
    _check_loss(loss)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm if max_norm is not None else float("inf"), error_if_nonfinite=True
    ).item()
    optimizer.step()
    return _metrics(responses, loss, mean, norm, updated=1)


def _check_loss(loss):
    if not isfinite(loss):
        raise FloatingPointError("Non-finite policy loss. Optimizer step cancelled.")


def _metrics(responses, loss, mean, norm, *, updated):
    return {
        "loss": loss,
        "updated": updated,
        "mean_reward": mean,
        "grad_norm": norm,
        "mean_response_tokens": sum(map(len, responses)) / len(responses),
        "num_samples": len(responses),
    }


def rl_step(
    model, optimizer, tokenizer, prompt_ids, reward_fn,
    *, max_new_tokens=32, num_samples=4, max_grad_norm=None,
) -> dict:
    """Sample fresh responses and perform a REINFORCE update when advantages are nonzero."""
    if (
        not isinstance(prompt_ids, np.ndarray) or prompt_ids.dtype != np.int64
        or prompt_ids.ndim != 1 or not prompt_ids.size
    ):
        raise ValueError("prompt_ids must be a nonempty one-dimensional np.ndarray of int64")
    for name, value in (("max_new_tokens", max_new_tokens), ("num_samples", num_samples)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite")

    config = model.config
    limit = min(max_new_tokens, config.max_seq_len - len(prompt_ids))
    if limit < 1:
        raise ValueError("prompt_ids must leave at least one token of context for the response")
    if np.any((prompt_ids < 0) | (prompt_ids >= config.vocab_size)):
        raise ValueError("prompt token ID is outside the model vocabulary")

    eos = tokenizer.eos_token_id
    roles = {getattr(tokenizer, name, None) for name in ("user_token_id", "assistant_token_id")}
    roles.discard(None)
    for token in roles | {eos}:
        if isinstance(token, bool) or not isinstance(token, Integral) or not 0 <= token < config.vocab_size:
            raise ValueError("EOS and role IDs must be valid vocabulary tokens")
    if eos in roles:
        raise ValueError("EOS must differ from the role tokens")
    assistant = getattr(tokenizer, "assistant_token_id", None)
    if assistant is not None and prompt_ids[-1] != assistant:
        raise ValueError("prompt_ids must end in the ASSISTANT role token")
    allowed = np.asarray([i for i in range(config.vocab_size) if i not in roles], dtype=np.int64)
    prompt = prompt_ids.tolist()

    def collect(sample):
        return _collect(prompt, sample, tokenizer.decode, reward_fn, eos, limit, num_samples)

    if isinstance(model, Module):
        return _numpy_step(model, optimizer, prompt, allowed, collect, max_grad_norm)
    return _torch_step(model, optimizer, prompt, allowed, collect, max_grad_norm)
