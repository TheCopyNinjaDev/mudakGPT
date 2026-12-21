import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mudakgpt.checkpoints import load_model, load_weights, save_weights
from mudakgpt.models.gpt import ModelConfig, Mudak
from mudakgpt.nn import LayerNorm, RMSNorm


class RMSNormTests(unittest.TestCase):
    def test_vector_no_centering_or_bias(self):
        norm = RMSNorm(3)
        x = np.array([2., 4., 6.])
        expected = x / np.sqrt(56 / 3 + 1e-5)
        np.testing.assert_allclose(norm.forward(x), expected)
        norm.backward(np.ones(3))
        np.testing.assert_allclose(norm.grad_gamma, expected)
        self.assertEqual([name for name, _, _ in norm.named_parameters()], ["weight"])
        np.testing.assert_array_equal(norm.forward(np.zeros(3)), np.zeros(3))
        self.assertTrue(np.isfinite(norm.backward(np.ones(3))).all())

    def test_batched_gradients_against_finite_differences(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 4, 3))
        dy = rng.normal(size=x.shape)
        norm = RMSNorm(3, eps=0.01)
        norm.gamma[:] = [0.5, -1.2, 2.0]
        norm.forward(x)
        dx = norm.backward(dy)
        eps = 1e-6
        for variable, grad in ((x, dx), (norm.gamma, norm.grad_gamma)):
            for idx in np.ndindex(variable.shape):
                original = variable[idx]
                variable[idx] = original + eps
                plus = np.sum(norm.forward(x) * dy)
                variable[idx] = original - eps
                minus = np.sum(norm.forward(x) * dy)
                variable[idx] = original
                np.testing.assert_allclose(grad[idx], (plus - minus) / (2 * eps), atol=1e-7)

    def test_accumulate_and_clear(self):
        x = np.arange(18.).reshape(2, 3, 3)
        norm = RMSNorm(3)
        expected = norm.forward(x).sum(axis=(0, 1))
        for sample in x:
            norm.forward(sample)
            norm.backward(np.ones_like(sample))
        np.testing.assert_allclose(norm.grad_gamma, expected)
        norm.zero_grad()
        np.testing.assert_array_equal(norm.grad_gamma, np.zeros(3))

    def test_model_and_checkpoints(self):
        model = Mudak(ModelConfig(11, 8, 6, 2, 16, 2, norm_type="rmsnorm"))
        for block in model.backbone.blocks:
            self.assertIsInstance(block.layer_norm1, RMSNorm)
            self.assertIsInstance(block.layer_norm2, RMSNorm)
        self.assertIsInstance(model.backbone.final_norm, RMSNorm)
        baseline = Mudak(ModelConfig(11, 8, 6, 2, 16, 2))
        x = np.array([[1, 2, 3], [4, 5, 6]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            save_weights(model, path)
            copy = load_model(path, 11)
            np.testing.assert_array_equal(copy.forward(x), model.forward(x))
            with self.assertRaises(ValueError):
                load_weights(baseline, path)

            config = asdict(baseline.config)
            del config["norm_type"]
            tensors = {name: w for name, w, _ in baseline.named_parameters()}
            np.savez(path, config=json.dumps(config), allow_pickle=False, **tensors)
            old = load_model(path, 11)
            self.assertIsInstance(old.backbone.final_norm, LayerNorm)
            np.testing.assert_array_equal(old.forward(x), baseline.forward(x))
