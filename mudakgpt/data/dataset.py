from collections.abc import Iterator

import numpy as np

from .tokenizer import Tokenizer


class Dataset:
    def __init__(self, tokens: np.ndarray, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.seq_len)

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= index < len(self):
            raise IndexError("Index out of range")

        x = self.tokens[index:index + self.seq_len]
        y = self.tokens[index + 1:index + self.seq_len + 1]

        return x, y


def prepare_dataset(text: str, tokenizer: Tokenizer, seq_len: int) -> Dataset:
    paragraphs = (paragraph.strip() for paragraph in text.split("\n\n"))
    tokens = np.concatenate([
        tokenizer.encode(paragraph, add_eos=True)
        for paragraph in paragraphs if paragraph
    ])
    return Dataset(tokens, seq_len)
