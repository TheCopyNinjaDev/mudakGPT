import json
from collections import Counter

import numpy as np


class Tokenizer:
    def __init__(self, text: str, num_merges: int = 128):
        if num_merges < 0:
            raise ValueError("num_merges must be non-negative")

        self.vocab = {i: bytes([i]) for i in range(256)}
        self.eos_token_id = 256
        self.vocab[self.eos_token_id] = b""
        self.user_token_id: int | None = None
        self.assistant_token_id: int | None = None
        self.merges: dict[tuple[int, int], int] = {}

        sequences = [list(line.encode("utf-8")) for line in text.splitlines()]
        for _ in range(num_merges):
            counts = Counter(
                pair for ids in sequences for pair in zip(ids, ids[1:])
            )
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < 2:
                break

            token_id = len(self.vocab)
            left, right = pair
            self.vocab[token_id] = self.vocab[left] + self.vocab[right]
            self.merges[pair] = token_id
            sequences = [self._merge(ids, pair, token_id) for ids in sequences]

        self.vocab_size = len(self.vocab)

    @staticmethod
    def _merge(ids: list[int], pair: tuple[int, int], token_id: int) -> list[int]:
        result = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                result.append(token_id)
                i += 2
            else:
                result.append(ids[i])
                i += 1
        return result

    def encode(self, text: str, add_eos: bool = False) -> np.ndarray:
        tokens = list(text.encode("utf-8"))
        # Порядок слияний совпадает с порядком обучения BPE.
        for pair, token_id in self.merges.items():
            tokens = self._merge(tokens, pair, token_id)

        if add_eos:
            tokens.append(self.eos_token_id)

        return np.array(tokens, dtype=np.int64)

    def decode(self, tokens: np.ndarray) -> str:
        data = b"".join(self.vocab[token] for token in tokens)
        return data.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        data = {
            "vocab": {
                token_id: list(value)
                for token_id, value in self.vocab.items()
            },
            "merges": [
                [left, right, token_id]
                for (left, right), token_id in self.merges.items()
            ],
            "eos_token_id": self.eos_token_id
        }

        if self.user_token_id is not None:
            data["user_token_id"] = self.user_token_id
            data["assistant_token_id"] = self.assistant_token_id

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        tokenizer = cls.__new__(cls)

        tokenizer.vocab = {
            int(token_id): bytes(value)
            for token_id, value in data["vocab"].items()
        }

        tokenizer.merges = {
            (left, right): token_id
            for left, right, token_id in data["merges"]
        }

        tokenizer.eos_token_id = data["eos_token_id"]
        tokenizer.user_token_id = data.get("user_token_id")
        tokenizer.assistant_token_id = data.get("assistant_token_id")
        tokenizer.vocab_size = len(tokenizer.vocab)

        return tokenizer
