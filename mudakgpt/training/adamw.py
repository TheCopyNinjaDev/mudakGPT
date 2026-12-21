import numpy as np


class AdamW:
    def __init__(
        self,
        parameters: list[tuple[np.ndarray, np.ndarray]],
        lr: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01
    ):
        self.parameters = list(parameters)

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        self.t = 0

        self.m = [
            np.zeros_like(parameter)
            for parameter, _ in self.parameters
        ]

        self.v = [
            np.zeros_like(parameter)
            for parameter, _ in self.parameters
        ]

    def step(self) -> None:
        self.t += 1

        for i, (parameter, gradient) in enumerate(self.parameters):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * gradient
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * gradient**2

            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)

            parameter -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * parameter)
