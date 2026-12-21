from collections.abc import Iterator

import numpy as np


class Module:
    """Walk submodules in construction order to preserve V1 parameter order."""

    def local_parameters(self) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        return iter(())

    def named_parameters(self) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        yield from self.local_parameters()
        for name, child in vars(self).items():
            if isinstance(child, Module):
                for key, weight, gradient in child.named_parameters():
                    yield f"{name}.{key}", weight, gradient
            elif isinstance(child, (list, tuple)):
                for i, layer in enumerate(child):
                    if isinstance(layer, Module):
                        for key, weight, gradient in layer.named_parameters():
                            yield f"{name}.{i}.{key}", weight, gradient

    def zero_grad(self) -> None:
        """Clear accumulated gradients without replacing the optimizer's buffers."""
        for _, gradient in self.parameters():
            gradient.fill(0)

    def parameters(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(weight, grad) for _, weight, grad in self.named_parameters()]
