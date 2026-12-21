from collections.abc import Iterable
from typing import Protocol

import numpy as np
from tqdm import tqdm

from ..data.batches import iter_batches
from ..data.dataset import Dataset
from .clipping import clip_grad_norm
from .loss import cross_entropy, cross_entropy_backward


class Predictor(Protocol):
    def forward(self, tokens: np.ndarray, /) -> np.ndarray: ...


class Trainable(Predictor, Protocol):
    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]: ...
    def backward(self, gradient: np.ndarray, /) -> None: ...


class Optimizer(Protocol):
    def step(self) -> None: ...


def evaluate(model: Predictor, dataset: Dataset, batch_size: int) -> float:
    """Mean cross-entropy over every target position in the validation windows."""
    total_loss = 0.0
    token_count = 0
    for x, y in iter_batches(dataset, batch_size, shuffle=False):
        total_loss += cross_entropy(model.forward(x), y) * y.size
        token_count += y.size
    if not token_count:
        raise ValueError("No validation windows. Check corpus length and sequence length.")
    return total_loss / token_count


def train_step(
    model: Trainable,
    x: np.ndarray,
    y: np.ndarray,
    optimizer: Optimizer,
    *,
    max_grad_norm: float | None = None,
) -> float:
    logits = model.forward(x)
    loss = cross_entropy(logits, y)
    model.backward(cross_entropy_backward(logits, y))
    if max_grad_norm is not None:
        clip_grad_norm(model.parameters(), max_grad_norm)
    optimizer.step()
    return loss


def train(
    model: Trainable,
    dataset: Iterable[tuple[np.ndarray, np.ndarray]],
    optimizer: Optimizer,
    epochs: int,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    max_grad_norm: float | None = None,
    val_dataset: Dataset | None = None,
    val_history: list[float] | None = None,
) -> list[float]:
    if val_dataset is not None and not len(val_dataset):
        raise ValueError("No validation windows. Check corpus length and sequence length.")
    if val_history is not None and val_dataset is None:
        raise ValueError("val_history requires val_dataset")
    history = []
    progress = tqdm(range(epochs), desc="Epoch", ncols=96 if val_dataset is not None else 76)
    for _ in progress:
        batches = dataset if batch_size == 1 and not shuffle else iter_batches(
            dataset, batch_size, shuffle=shuffle
        )
        total_loss = 0.0
        token_count = 0
        for x, y in batches:
            loss = train_step(model, x, y, optimizer, max_grad_norm=max_grad_norm)
            total_loss += loss * y.size
            token_count += y.size
        if not token_count:
            raise ValueError("No training windows. Check corpus length and sequence length.")
        history.append(total_loss / token_count)
        metrics = f"Loss={history[-1]:.6f}"
        if val_dataset is not None:
            val_loss = evaluate(model, val_dataset, batch_size)
            if val_history is not None:
                val_history.append(val_loss)
            metrics = f"Train={history[-1]:.4f}, Val={val_loss:.4f}, PPL={np.exp(val_loss):.2f}"
        lr = getattr(optimizer, "lr", None)
        if lr is not None:
            metrics += f", LR={lr:.2e}"
        progress.set_postfix_str(metrics, refresh=False)
    return history
