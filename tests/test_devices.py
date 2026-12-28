import unittest
from unittest.mock import patch

from mudakgpt.devices import available_devices, device_picker, resolve_device
from mudakgpt.models.gpt import Mudak, mudak_v1_config
from mudakgpt.training import AdamW, setup_training


class DeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda_then_metal_then_cpu(self):
        with (
            patch("torch.cuda.is_available", return_value=True) as cuda,
            patch("torch.cuda.get_device_name", return_value="Test GPU"),
            patch("torch.backends.mps.is_available", return_value=True) as mps,
        ):
            self.assertEqual(resolve_device("auto"), "cuda")
            self.assertEqual(resolve_device("GPU"), "cuda")
            self.assertEqual(resolve_device("metal"), "mps")
            self.assertEqual(resolve_device("cpu"), "cpu")
            self.assertIn("Test GPU", available_devices()["cuda"])
            cuda.return_value = False
            self.assertEqual(resolve_device("auto"), "mps")
            mps.return_value = False
            self.assertEqual(resolve_device("auto"), "cpu")

    def test_requested_accelerator_never_silently_uses_cpu(self):
        config = mudak_v1_config(13)
        with patch("mudakgpt.devices.available_devices", return_value={"cpu": "CPU"}):
            for name in ("cuda", "gpu", "mps", "metal"):
                with self.subTest(name=name), self.assertRaises(RuntimeError):
                    setup_training(config, device=name)
            with self.assertRaises(ValueError):
                setup_training(config, device="unknown")
            model, optimizer = setup_training(config, device="auto")
            self.assertIsInstance(model, Mudak)
            self.assertIsInstance(optimizer, AdamW)

    def test_widget_lists_available_devices_and_run_all_keeps_selection(self):
        devices = {"mps": "Apple Metal", "cpu": "CPU"}
        device_picker.cache_clear()
        self.addCleanup(device_picker.cache_clear)
        with patch("mudakgpt.devices.available_devices", return_value=devices):
            picker = device_picker("auto")
            self.addCleanup(picker.close)
            self.assertEqual([v for _, v in picker.options], ["auto", "mps", "cpu"])
            self.assertEqual(picker.value, "auto")
            picker.value = "cpu"
            self.assertEqual(device_picker("auto").value, "cpu")
