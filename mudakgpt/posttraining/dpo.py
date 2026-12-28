"""Direct Preference Optimization over one explicitly labeled response pair."""

from itertools import chain
from math import isfinite

import numpy as np

from ..nn.module import Module
from ..training.clipping import clip_grad_norm


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _prepare(model, reference, prompt, chosen, rejected, beta):
    _positive(beta, "beta")
    if model is reference:
        raise ValueError("Policy and reference must be separate models")
    if model.config.vocab_size != reference.config.vocab_size:
        raise ValueError("Policy and reference must use the same vocabulary")
    limit = min(model.config.max_seq_len, reference.config.max_seq_len)
    if limit < 1:
        raise ValueError("max_seq_len must be positive")

    for name, ids in (("prompt_ids", prompt), ("chosen_ids", chosen), ("rejected_ids", rejected)):
        if not isinstance(ids, np.ndarray) or ids.dtype != np.int64:
            raise TypeError(f"{name} must be an np.ndarray of dtype int64")
        if ids.ndim != 1 or not ids.size:
            raise ValueError(f"{name} must be nonempty and one-dimensional")
        if ids.min() < 0 or ids.max() >= model.config.vocab_size:
            raise ValueError(f"{name} contains an ID outside the vocabulary")
    if chosen[-1] != rejected[-1]:
        raise ValueError("Both responses must end with the same EOS ID")

    return (np.concatenate((prompt, chosen)), np.concatenate((prompt, rejected))), prompt.size, limit


def _windows(sequence, prompt_size, limit):
    # Score all targets that fit in the first pass, then use a full rolling
    # context for each subsequent target. The target itself stays outside the input.
    end = min(sequence.size - 1, limit)
    if prompt_size <= end:
        yield sequence[:end], slice(prompt_size - 1, end), sequence[prompt_size:end + 1]
    for target in range(max(prompt_size, end + 1), sequence.size):
        yield sequence[target - limit:target], slice(-1, None), sequence[target:target + 1]


def _numpy_window(model, inputs, rows, targets):
    logits = model.forward(inputs)
    shifted = logits[rows].astype(np.float64)
    shifted -= shifted.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizer = exponentials.sum(axis=-1, keepdims=True)
    indices = np.arange(targets.size), targets
    score = (shifted[indices] - np.log(normalizer[:, 0])).sum()
    return score, logits, exponentials, normalizer


def _numpy_run(model, reference, sequences, prompt_size, limit, beta, optimizer, max_grad_norm):
    params = model.parameters()
    ref_arrays = tuple(chain.from_iterable(reference.parameters()))
    if any(np.shares_memory(a, b) for a in chain.from_iterable(params) for b in ref_arrays):
        raise ValueError("Policy and reference must not share parameter or gradient storage")
    if optimizer is not None:
        allowed = {(id(weight), id(grad)) for weight, grad in params}
        pairs = [(id(weight), id(grad)) for weight, grad in optimizer.parameters]
        if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= allowed:
            raise ValueError("Optimizer must own distinct policy parameter/gradient pairs")

    def log_ratio(sequence):
        ratio = 0.0
        for window in _windows(sequence, prompt_size, limit):
            policy_score = _numpy_window(model, *window)[0]
            reference_score = _numpy_window(reference, *window)[0]
            ratio += policy_score - reference_score
        return ratio

    margin = beta * (log_ratio(sequences[0]) - log_ratio(sequences[1]))
    loss = float(np.logaddexp(0.0, -margin))
    if not isfinite(loss):
        raise FloatingPointError("Non-finite DPO loss")
    if optimizer is not None:
        model.zero_grad()
        # d softplus(-margin) / d log p_chosen = -beta * sigmoid(-margin).
        scale = -beta * np.exp(-np.logaddexp(0.0, margin))
        for sequence, sign in zip(sequences, (1, -1), strict=True):
            for inputs, rows, targets in _windows(sequence, prompt_size, limit):
                # Mudak retains just one forward cache. Recompute immediately
                # before backward and accumulate both responses in one update.
                _, logits, exponentials, normalizer = _numpy_window(model, inputs, rows, targets)
                derivative = -exponentials / normalizer
                derivative[np.arange(targets.size), targets] += 1
                gradient = np.zeros_like(logits)
                gradient[rows] = scale * sign * derivative
                model.backward(gradient)
        if max_grad_norm is not None:
            clip_grad_norm(params, max_grad_norm)
        optimizer.step()
    return loss


def _torch_run(model, reference, sequences, prompt_size, limit, beta, optimizer, max_grad_norm):
    import torch
    from torch.nn import functional as F

    if not isinstance(model, torch.nn.Module) or not isinstance(reference, torch.nn.Module):
        raise TypeError("Use two NumPy models or two PyTorch models")
    params = list(model.parameters())
    ref_params = list(reference.parameters())

    def storage(tensor):
        return tensor.device, tensor.untyped_storage().data_ptr()

    ref_storage = {storage(tensor) for tensor in chain(ref_params, reference.buffers()) if tensor.numel()}
    if any(storage(tensor) in ref_storage for tensor in chain(params, model.buffers()) if tensor.numel()):
        raise ValueError("Policy and reference must not share tensor storage")
    if optimizer is not None:
        ids = [id(param) for group in optimizer.param_groups for param in group["params"]]
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= {id(param) for param in params}:
            raise ValueError("Optimizer must own distinct policy parameters")

    def window_score(network, device, window):
        inputs, rows, targets = window
        logits = network(torch.as_tensor(inputs, device=device))[rows]
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        ids = torch.as_tensor(targets, device=device).unsqueeze(-1)
        return F.log_softmax(logits, dim=-1).gather(-1, ids).sum()

    def score(network, sequence, device):
        return sum(
            window_score(network, device, window)
            for window in _windows(sequence, prompt_size, limit)
        )

    policy_device = params[0].device
    reference_device = ref_params[0].device
    with torch.no_grad():
        ref_chosen, ref_rejected = (
            score(reference, sequence, reference_device).to(policy_device) for sequence in sequences
        )

        chosen, rejected = (score(model, sequence, policy_device) for sequence in sequences)
        margin = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
        loss = -F.logsigmoid(margin)
    value = float(loss.item())
    if not isfinite(value):
        raise FloatingPointError("Non-finite DPO loss")
    if optimizer is not None:
        model.zero_grad(set_to_none=True)
        # The pair-level derivative is constant across its windows. Replay
        # each deterministic policy forward and free its graph on backward.
        scale = -beta * F.logsigmoid(-margin).exp()
        with torch.enable_grad():
            for sequence, sign in zip(sequences, (1, -1), strict=True):
                for window in _windows(sequence, prompt_size, limit):
                    (sign * scale * window_score(model, policy_device, window)).backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
    return value


def _run(model, reference, prompt, chosen, rejected, beta, optimizer=None, max_grad_norm=None):
    if max_grad_norm is not None:
        _positive(max_grad_norm, "max_grad_norm")
    numpy_model = isinstance(model, Module)
    if numpy_model != isinstance(reference, Module):
        raise TypeError("Use two NumPy models or two PyTorch models")
    prepared = _prepare(model, reference, prompt, chosen, rejected, beta)
    run = _numpy_run if numpy_model else _torch_run
    return run(model, reference, *prepared, beta, optimizer, max_grad_norm)


def dpo_loss(model, reference, prompt_ids, chosen_ids, rejected_ids, *, beta=0.1) -> float:
    """Return DPO loss for one pair without computing or updating gradients."""
    return _run(model, reference, prompt_ids, chosen_ids, rejected_ids, beta)


def dpo_step(
    model, reference, optimizer, prompt_ids, chosen_ids, rejected_ids, *, beta=0.1, max_grad_norm=None
) -> float:
    """Update the policy once and return the loss measured before the update."""
    if optimizer is None:
        raise TypeError("dpo_step requires a policy optimizer")
    return _run(model, reference, prompt_ids, chosen_ids, rejected_ids, beta, optimizer, max_grad_norm)
