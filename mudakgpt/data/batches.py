from collections.abc import Iterable, Iterator
from itertools import batched

import numpy as np

from .dataset import Dataset

Sample = tuple[np.ndarray, np.ndarray]


def iter_batches(
    dataset: Iterable[Sample], batch_size: int, *, shuffle: bool = False
) -> Iterator[Sample]:
    """Stack aligned windows into (batch, time), retaining the final short batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    samples = dataset
    if shuffle:
        # Shuffle indices so overlapping windows stay views of the original corpus.
        indexed = dataset if isinstance(dataset, Dataset) else list(dataset)
        samples = (indexed[i] for i in np.random.permutation(len(indexed)))

    for group in batched(samples, batch_size):
        inputs, targets = zip(*group)
        yield np.stack(inputs), np.stack(targets)
