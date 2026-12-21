from collections.abc import Iterable
from typing import Protocol

import numpy as np
from tqdm import tqdm

from .loss import cross_entropy, cross_entropy_backward


class Trainable(Protocol):
    def forward(self, tokens: np.ndarray) -> np.ndarray: ...
    def backward(self, gradient: np.ndarray) -> None: ...


class Optimizer(Protocol):
    def step(self) -> None: ...


def train_step(model: Trainable, x: np.ndarray, y: np.ndarray, optimizer: Optimizer) -> float:
    logits = model.forward(x)
    loss = cross_entropy(logits, y)
    model.backward(cross_entropy_backward(logits, y))
    optimizer.step()
    return loss


def train(
    model: Trainable,
    dataset: Iterable[tuple[np.ndarray, np.ndarray]],
    optimizer: Optimizer,
    epochs: int,
) -> list[float]:
    history = []
    for epoch in tqdm(range(epochs)):
        errors = [train_step(model, x, y, optimizer) for x, y in dataset]
        if not errors:
            raise ValueError("No training windows. Check corpus length and sequence length.")
        history.append(float(np.mean(errors)))
        print(f"Epoch {epoch + 1}, Loss: {history[-1]:.6f}")
    return history
