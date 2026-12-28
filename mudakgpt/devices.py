"""Device selection for the notebook and Python callers."""

from functools import lru_cache

import torch


def available_devices() -> dict[str, str]:
    """The first available device is the default for automatic selection."""
    devices = {}
    if torch.cuda.is_available():
        devices["cuda"] = f"NVIDIA CUDA · {torch.cuda.get_device_name()}"
    if torch.backends.mps.is_available():
        devices["mps"] = "Apple Metal (MPS)"
    devices["cpu"] = "CPU · NumPy"
    return devices


def resolve_device(device: str) -> str:
    name = device.strip().lower()
    if name == "cpu":
        return name
    name = {"metal": "mps", "gpu": "cuda"}.get(name, name)
    devices = available_devices()
    if name == "auto":
        return next(iter(devices))
    if name in devices:
        return name
    if name == "cuda":
        raise RuntimeError("CUDA недоступна. Нужны видеокарта NVIDIA, драйвер и PyTorch с CUDA.")
    if name == "mps":
        raise RuntimeError("Metal (MPS) недоступен. Нужен Mac с поддержкой MPS и PyTorch для macOS.")
    raise ValueError("Устройство должно быть auto, cuda, metal (mps) или cpu.")


@lru_cache(maxsize=1)
def device_picker(default: str = "auto"):
    """Reuse the same widget when Run All re-executes the first cell."""
    from ipywidgets import Dropdown, Layout

    devices = available_devices()
    options = [(f"Авто → {next(iter(devices.values()))}", "auto")]
    options.extend((label, name) for name, label in devices.items())
    return Dropdown(
        options=options,
        value="auto" if default == "auto" else resolve_device(default),
        description="Устройство",
        style={"description_width": "initial"},
        layout=Layout(width="100%", max_width="440px", margin="0"),
    )
