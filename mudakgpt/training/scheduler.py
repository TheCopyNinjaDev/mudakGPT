from dataclasses import dataclass
from math import cos, isfinite, pi


@dataclass(frozen=True, kw_only=True)
class WarmupCosineLR:
    """Learning rate for a one-based optimizer update, clamped after training."""

    total_steps: int
    warmup_steps: int
    peak_lr: float
    min_lr: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("Expected 0 <= warmup_steps < total_steps")
        if not (isfinite(self.peak_lr) and self.peak_lr > 0 and 0 <= self.min_lr <= self.peak_lr):
            raise ValueError("Expected a finite positive peak_lr and 0 <= min_lr <= peak_lr")

    def __call__(self, step: int) -> float:
        if step < 1:
            raise ValueError("Optimizer steps start at 1")
        peak_step = max(1, self.warmup_steps)
        if step <= peak_step:
            return self.peak_lr * (step / peak_step)
        if step >= self.total_steps:
            return self.min_lr
        progress = (step - peak_step) / (self.total_steps - peak_step)
        return self.min_lr + (self.peak_lr - self.min_lr) * (1 + cos(pi * progress)) / 2
