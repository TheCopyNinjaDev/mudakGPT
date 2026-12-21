import numpy as np

from .module import Module


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.weight = np.random.randn(num_embeddings, embedding_dim) * 0.02
        self.grad_weight = np.zeros_like(self.weight)

    def local_parameters(self):
        yield "weight", self.weight, self.grad_weight

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        self.token_ids = token_ids
        return self.weight[token_ids]

    def backward(self, grad_output: np.ndarray) -> None:
        self.grad_weight.fill(0)
        np.add.at(self.grad_weight, self.token_ids, grad_output)


class PositionalEmbedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        self.weight = np.random.randn(num_embeddings, embedding_dim) * 0.02
        self.grad_weight = np.zeros_like(self.weight)

    def local_parameters(self):
        yield "weight", self.weight, self.grad_weight

    def forward(self, seq_len: int) -> np.ndarray:
        return self.weight[:seq_len]

    def backward(self, grad_output: np.ndarray) -> None:
        self.grad_weight.fill(0)
        if grad_output.ndim == 3:
            grad_output = grad_output.sum(axis=0)
        self.grad_weight[:len(grad_output)] = grad_output
