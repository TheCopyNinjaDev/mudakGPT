import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mudakgpt.checkpoints import load_model, save_weights
from mudakgpt.checkpoints.gguf import export
from mudakgpt.models.gpt import Mudak, mudak_v1_config
from mudakgpt.nn import SwiGLU
from mudakgpt.nn.functional import silu, silu_backward
from mudakgpt.training import AdamW, train_step


class SwiGLUTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)

    def test_silu(self):
        x = np.array([-1000., -1., 0., 1., 1000.])
        with np.errstate(over="raise"):
            np.testing.assert_allclose(silu(x), [0, -0.26894142, 0, 0.73105858, 1000])
            np.testing.assert_allclose(
                silu_backward(x, np.ones_like(x)), [0, 0.07232949, 0.5, 0.92767051, 1]
            )

    def test_batched_input_and_parameter_gradients(self):
        layer = SwiGLU(3, 4)
        x = np.random.randn(2, 3, 3)
        grad = np.random.randn(*x.shape)
        layer.forward(x)
        dx = layer.backward(grad)
        eps = 1e-5
        for name, value, gradient in [("input", x, dx), *layer.named_parameters()]:
            numeric = np.empty_like(value)
            for i in np.ndindex(value.shape):
                original = value[i]
                value[i] = original + eps
                plus = layer.forward(x)
                value[i] = original - eps
                minus = layer.forward(x)
                value[i] = original
                numeric[i] = np.sum((plus - minus) * grad) / (2 * eps)
            np.testing.assert_allclose(gradient, numeric, atol=1e-8, err_msg=name)

    def test_training_and_checkpoint(self):
        config = mudak_v1_config(11, norm_type="rmsnorm", ffn_type="swiglu")
        model = Mudak(config)
        x = np.array([[1, 2, 3], [4, 5, 6]])
        before = model.forward(x)
        loss = train_step(model, x, x + 1, AdamW(model.parameters()))
        self.assertTrue(np.isfinite(loss))
        after = model.forward(x)
        self.assertFalse(np.array_equal(before, after))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            save_weights(model, path)
            restored = load_model(path, 11)
            self.assertEqual(restored.config, config)
            np.testing.assert_array_equal(restored.forward(x), after)

    def test_gguf_rejects_swiglu(self):
        model = Mudak(mudak_v1_config(3, use_rope=False, ffn_type="swiglu"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_weights(model, root / "mudakV1.npz")
            (root / "tokenizer.json").write_text(json.dumps({"vocab": ["a", "b", "c"]}))
            with self.assertRaisesRegex(ValueError, "SwiGLU"):
                export(root)
