"""Training on device, with the same update schedule and token weighting as NumPy."""

from collections.abc import Callable, Iterable
from itertools import batched
from math import isfinite

import torch
from torch import Tensor
from torch.nn import functional as F

from ..data import Dataset
from ..data.batches import iter_batches
from ..devices import resolve_device
from ..models.gpt import ModelConfig, Mudak
from ..models.gpt.torch_model import TorchMudak
from .adamw import AdamW


class TorchAdamW(torch.optim.AdamW):
    """Apply the project's one-based LR schedule once per optimizer update."""

    def __init__(self, parameters, lr: float | Callable[[int], float] = 3e-4):
        self.scheduler = lr if callable(lr) else None
        self.t = 0
        super().__init__(parameters, lr=lr(1) if callable(lr) else lr, weight_decay=0.01)

    @property
    def lr(self) -> float:
        return self.param_groups[0]["lr"]

    def step(self, closure=None):
        if self.scheduler is not None and self.t:
            lr = self.scheduler(self.t + 1)
            for group in self.param_groups:
                group["lr"] = lr
        result = super().step(closure)
        self.t += 1
        return result


def setup_training(
    config: ModelConfig, *, device: str = "auto", lr: float | Callable[[int], float] = 3e-4
) -> tuple[Mudak, AdamW] | tuple[TorchMudak, TorchAdamW]:
    """Choose the implementation before constructing the optimizer."""
    selected = resolve_device(device)
    source = Mudak(config)
    if selected == "cpu":
        return source, AdamW(source.parameters(), lr=lr)
    model = TorchMudak(source, selected)
    return model, TorchAdamW(model.parameters(), lr=lr)


def as_batch(x, y, device) -> tuple[Tensor, Tensor]:
    return (torch.as_tensor(x, device=device, dtype=torch.long),
            torch.as_tensor(y, device=device, dtype=torch.long))


class TorchBatches:
    """Upload corpus tokens once. Gather only this batch of overlapping windows."""

    def __init__(self, dataset, device, batch_size: int, shuffle: bool = False):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = device
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.dataset = dataset
        self.windows = None
        if isinstance(dataset, Dataset) and len(dataset):
            tokens = torch.as_tensor(dataset.tokens, dtype=torch.long, device=device)
            self.windows = tokens.unfold(0, dataset.seq_len + 1, 1)

    def __iter__(self):
        if self.windows is None:
            batches = self.dataset if self.batch_size == 1 and not self.shuffle else iter_batches(
                self.dataset, self.batch_size, shuffle=self.shuffle
            )
            for x, y in batches:
                yield as_batch(x, y, self.device)
            return
        if self.shuffle:
            indices = torch.randperm(len(self.windows), device=self.device)
            batches = (self.windows.index_select(0, ids) for ids in indices.split(self.batch_size))
        else:
            batches = self.windows.split(self.batch_size)
        for batch in batches:
            yield batch[:, :-1], batch[:, 1:]


def _loss(model: TorchMudak, x: Tensor, y: Tensor) -> Tensor:
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, -2), y.reshape(-1), reduction="sum")


def train_epoch(
    model: TorchMudak, batches: Iterable[tuple[Tensor, Tensor]], optimizer,
    accumulation_steps: int, max_grad_norm: float | None,
) -> float:
    if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
        raise ValueError("max_grad_norm must be positive and finite")
    model.train()
    total = torch.zeros((), device=model.device)
    count = 0
    for group in batched(batches, accumulation_steps):
        model.zero_grad(set_to_none=True)
        group_tokens = sum(y.numel() for _, y in group)
        for x, y in group:
            loss = _loss(model, x, y)
            (loss / group_tokens).backward()
            total += loss.detach()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        count += group_tokens
    if not count:
        raise ValueError("No training windows. Check corpus length and sequence length.")
    return (total / count).item()


@torch.inference_mode()
def evaluate_batches(model: TorchMudak, batches: TorchBatches) -> float:
    training = model.training
    model.eval()
    try:
        total = torch.zeros((), device=model.device)
        count = 0
        for x, y in batches:
            total += _loss(model, x, y)
            count += y.numel()
        if not count:
            raise ValueError("No validation windows. Check corpus length and sequence length.")
        return (total / count).item()
    finally:
        model.train(training)
