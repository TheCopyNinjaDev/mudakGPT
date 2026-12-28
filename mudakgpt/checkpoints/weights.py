import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ..devices import resolve_device
from ..models.gpt import ModelConfig, Mudak, mudak_v1_config
from ..models.gpt.torch_model import TorchMudak


def _weights(model: Mudak | TorchMudak):
    if isinstance(model, TorchMudak):
        return model.checkpoint_tensors()
    return {name: weight for name, weight, _ in model.named_parameters()}


def save_weights(model: Mudak | TorchMudak, path: str | Path) -> None:
    tensors = _weights(model)
    if isinstance(model, TorchMudak):
        tensors = {name: value.cpu().numpy() for name, value in tensors.items()}
    np.savez(path, config=json.dumps(asdict(model.config)), allow_pickle=False, **tensors)


def _read_config(archive) -> ModelConfig:
    config = json.loads(archive["config"].item())
    # Checkpoints saved before RoPE always used learned positions.
    config.setdefault("use_rope", False)
    return ModelConfig(**config)


def _restore(model: Mudak | TorchMudak, archive) -> None:
    # Original V1 archives only stored param_0, param_1, ... in construction order.
    legacy = "config" not in archive
    if not legacy and _read_config(archive) != model.config:
        raise ValueError("Checkpoint architecture does not match model")

    expected = {
        f"param_{i}" if legacy else name: weight
        for i, (name, weight) in enumerate(_weights(model).items())
    }
    if set(archive.files) - {"config"} != set(expected):
        raise ValueError("Checkpoint parameters do not match model")

    # Validate every tensor before mutating an existing model.
    tensors = {}
    for key, weight in expected.items():
        value = archive[key]
        if isinstance(weight, torch.Tensor) and value.dtype.kind == "f":
            value = value.astype(np.float32, copy=False)
        if value.shape != weight.shape or value.dtype.kind != "f" or not np.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor {key}, expected finite {weight.shape}")
        tensors[key] = value
    for key, weight in expected.items():
        if isinstance(weight, torch.Tensor):
            weight.copy_(torch.from_numpy(tensors[key]))
        else:
            weight[:] = tensors[key]


def load_weights(model: Mudak | TorchMudak, path: str | Path) -> None:
    with np.load(path, allow_pickle=False) as archive:
        _restore(model, archive)


def load_model(path: str | Path, vocab_size: int, *, device: str = "cpu") -> Mudak | TorchMudak:
    selected = resolve_device(device)
    with np.load(path, allow_pickle=False) as archive:
        if "config" in archive:
            config = _read_config(archive)
        else:
            config = mudak_v1_config(vocab_size, use_rope=False)
        if config.vocab_size != vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match checkpoint")
        model = Mudak(config)
        if selected != "cpu":
            model = TorchMudak(model, selected)
        _restore(model, archive)
        return model
