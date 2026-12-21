from collections.abc import Iterable
from typing import Protocol

import numpy as np
from tqdm import tqdm

from ..data.batches import iter_batches
from .clipping import clip_grad_norm
from .loss import cross_entropy, cross_entropy_backward


class Trainable(Protocol):
    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]: ...
    def forward(self, tokens: np.ndarray, /) -> np.ndarray: ...
    def backward(self, gradient: np.ndarray, /) -> None: ...


class Optimizer(Protocol):
    def step(self) -> None: ...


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
) -> list[float]:
    history = []
    progress = tqdm(range(epochs), desc="Epoch", ncols=76)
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
        lr = getattr(optimizer, "lr", None)
        if lr is not None:
            metrics += f", LR={lr:.2e}"
        progress.set_postfix_str(metrics, refresh=False)
    return history
