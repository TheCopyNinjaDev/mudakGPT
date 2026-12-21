import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..models.gpt import ModelConfig, Mudak, mudak_v1_config


def save_weights(model: Mudak, path: str | Path) -> None:
    tensors = {name: weight for name, weight, _ in model.named_parameters()}
    np.savez(path, config=json.dumps(asdict(model.config)), allow_pickle=False, **tensors)


def _restore(model: Mudak, archive) -> None:
    # Original V1 archives only stored param_0, param_1, ... in construction order.
    legacy = "config" not in archive
    if not legacy and ModelConfig(**json.loads(archive["config"].item())) != model.config:
        raise ValueError("Checkpoint architecture does not match model")

    expected = {
        f"param_{i}" if legacy else name: weight
        for i, (name, weight, _) in enumerate(model.named_parameters())
    }
    if set(archive.files) - {"config"} != set(expected):
        raise ValueError("Checkpoint parameters do not match model")

    # Validate every tensor before mutating an existing model.
    tensors = {}
    for key, weight in expected.items():
        value = archive[key]
        if value.shape != weight.shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor {key}, expected finite {weight.shape}")
        tensors[key] = value
    for key, weight in expected.items():
        weight[:] = tensors[key]


def load_weights(model: Mudak, path: str | Path) -> None:
    with np.load(path, allow_pickle=False) as archive:
        _restore(model, archive)


def load_model(path: str | Path, vocab_size: int) -> Mudak:
    with np.load(path, allow_pickle=False) as archive:
        if "config" in archive:
            config = ModelConfig(**json.loads(archive["config"].item()))
        else:
            config = mudak_v1_config(vocab_size)
        if config.vocab_size != vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match checkpoint")
        model = Mudak(config)
        _restore(model, archive)
        return model
