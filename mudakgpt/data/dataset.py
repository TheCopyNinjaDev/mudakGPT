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


def encode_corpus(text: str, tokenizer: Tokenizer) -> np.ndarray:
    paragraphs = (paragraph.strip() for paragraph in text.split("\n\n"))
    return np.concatenate([
        tokenizer.encode(paragraph, add_eos=True)
        for paragraph in paragraphs if paragraph
    ])


def tokenize_for_split(
    text: str, train_ratio: float = 0.9, num_merges: int = 128
) -> tuple[Tokenizer, np.ndarray]:
    """Fit BPE on a prefix that fits entirely before the token split."""
    if not 0 < train_ratio < 1 or not text.strip():
        raise ValueError("Expected a non-empty corpus and 0 < train_ratio < 1")

    # Character and token boundaries can differ. Shrink the fit prefix if needed.
    end = int(len(text) * train_ratio)
    while True:
        prefix = text[:end]
        tokenizer = Tokenizer(prefix, num_merges=num_merges)
        tokens = encode_corpus(text, tokenizer)
        split = int(len(tokens) * train_ratio)
        normalized = "".join(p.strip() for p in prefix.split("\n\n"))
        if tokenizer.decode(tokens[:split]).startswith(normalized):
            return tokenizer, tokens
        end = int(end * 0.9)


def prepare_dataset(text: str, tokenizer: Tokenizer, seq_len: int) -> Dataset:
    return Dataset(encode_corpus(text, tokenizer), seq_len)


def split_dataset(
    tokens: np.ndarray, seq_len: int, train_ratio: float = 0.9
) -> tuple[Dataset, Dataset]:
    """Split contiguous token positions before creating next-token windows."""
    if not 0 < train_ratio < 1 or seq_len < 1:
        raise ValueError("Expected 0 < train_ratio < 1 and positive seq_len")
    split = int(len(tokens) * train_ratio)
    if min(split, len(tokens) - split) <= seq_len:
        raise ValueError(f"Each split needs at least {seq_len + 1} tokens")
    return Dataset(tokens[:split], seq_len), Dataset(tokens[split:], seq_len)
