from collections.abc import Iterable
from functools import partial
from itertools import chain, islice
from typing import Protocol

import numpy as np
from tqdm import tqdm

from ..data.batches import iter_batches
from ..data.dataset import Dataset
from ..models.gpt.torch_model import TorchMudak
from . import torch_training
from .clipping import clip_grad_norm
from .loss import cross_entropy, cross_entropy_backward


class Predictor(Protocol):
    def forward(self, tokens: np.ndarray, /) -> np.ndarray: ...


class Trainable(Predictor, Protocol):
    def zero_grad(self) -> None: ...
    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]: ...
    def backward(self, gradient: np.ndarray, /) -> None: ...


class Optimizer(Protocol):
    def step(self) -> None: ...


def evaluate(model: Predictor | TorchMudak, dataset: Dataset, batch_size: int) -> float:
    """Mean cross-entropy over every target position in the validation windows."""
    if isinstance(model, TorchMudak):
        batches = torch_training.TorchBatches(dataset, model.device, batch_size)
        return torch_training.evaluate_batches(model, batches)
    total_loss = 0.0
    token_count = 0
    for x, y in iter_batches(dataset, batch_size, shuffle=False):
        total_loss += cross_entropy(model.forward(x), y) * y.size
        token_count += y.size
    if not token_count:
        raise ValueError("No validation windows. Check corpus length and sequence length.")
    return total_loss / token_count


def train_step(
    model: Trainable | TorchMudak,
    x: np.ndarray,
    y: np.ndarray,
    optimizer: Optimizer,
    *,
    max_grad_norm: float | None = None,
) -> float:
    if isinstance(model, TorchMudak):
        batch = torch_training.as_batch(x, y, model.device)
        return torch_training.train_epoch(model, [batch], optimizer, 1, max_grad_norm)
    model.zero_grad()
    loss = _backward(model, x, y, accumulate=False)
    _update(model, optimizer, max_grad_norm)
    return loss


def _backward(model: Trainable, x: np.ndarray, y: np.ndarray, *, accumulate: bool) -> float:
    logits = model.forward(x)
    loss = cross_entropy(logits, y)
    gradient = cross_entropy_backward(logits, y)
    if accumulate:
        # Undo the microbatch mean. The group is normalized once by its actual size.
        gradient *= y.size
    model.backward(gradient)
    return loss


def _update(
    model: Trainable, optimizer: Optimizer, max_grad_norm: float | None
) -> None:
    if max_grad_norm is not None:
        clip_grad_norm(model.parameters(), max_grad_norm)
    optimizer.step()


def _numpy_epoch(
    model: Trainable, dataset: Iterable[tuple[np.ndarray, np.ndarray]], optimizer: Optimizer, batch_size: int,
    accumulation_steps: int, shuffle: bool, max_grad_norm: float | None,
) -> float:
    batches = dataset if batch_size == 1 and not shuffle else iter_batches(
        dataset, batch_size, shuffle=shuffle
    )
    total_loss = 0.0
    token_count = 0
    remaining = iter(batches)
    for first in remaining:
        model.zero_grad()
        group_tokens = 0
        # Consume the group lazily, including a shorter final group.
        for x, y in chain((first,), islice(remaining, accumulation_steps - 1)):
            loss = _backward(model, x, y, accumulate=accumulation_steps > 1)
            total_loss += loss * y.size
            group_tokens += y.size
        if accumulation_steps > 1:
            for _, gradient in model.parameters():
                gradient /= group_tokens
        _update(model, optimizer, max_grad_norm)
        token_count += group_tokens
    if not token_count:
        raise ValueError("No training windows. Check corpus length and sequence length.")
    return total_loss / token_count


def train(
    model: Trainable | TorchMudak,
    dataset: Iterable[tuple[np.ndarray, np.ndarray]],
    optimizer: Optimizer,
    epochs: int,
    *,
    batch_size: int = 1,
    accumulation_steps: int = 1,
    shuffle: bool = False,
    max_grad_norm: float | None = None,
    val_dataset: Dataset | None = None,
    val_history: list[float] | None = None,
) -> list[float]:
    if not isinstance(accumulation_steps, int) or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    if val_dataset is not None and not len(val_dataset):
        raise ValueError("No validation windows. Check corpus length and sequence length.")
    if val_history is not None and val_dataset is None:
        raise ValueError("val_history requires val_dataset")
    validate = None
    if isinstance(model, TorchMudak):
        train_batches = torch_training.TorchBatches(dataset, model.device, batch_size, shuffle)
        run_epoch = partial(
            torch_training.train_epoch, model, train_batches, optimizer, accumulation_steps, max_grad_norm
        )
        if val_dataset is not None:
            val_batches = torch_training.TorchBatches(val_dataset, model.device, batch_size)
            validate = partial(torch_training.evaluate_batches, model, val_batches)
    else:
        run_epoch = partial(
            _numpy_epoch, model, dataset, optimizer, batch_size, accumulation_steps, shuffle, max_grad_norm
        )
        if val_dataset is not None:
            validate = partial(evaluate, model, val_dataset, batch_size)
    history = []
    progress = tqdm(range(epochs), desc="Epoch", ncols=108 if val_dataset is not None else 76)
    for _ in progress:
        history.append(run_epoch())
        metrics = f"Loss={history[-1]:.6f}"
        if validate is not None:
            val_loss = validate()
            if val_history is not None:
                val_history.append(val_loss)
            metrics = f"Train={history[-1]:.4f}, Val={val_loss:.4f}, PPL={np.exp(val_loss):.2f}"
        lr = getattr(optimizer, "lr", None)
        if lr is not None:
            metrics += f", LR={lr:.2e}"
        progress.set_postfix_str(metrics, refresh=False)
    return history
