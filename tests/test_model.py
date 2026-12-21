import tempfile
import unittest
from pathlib import Path

import numpy as np

from mudakgpt.checkpoints import load_model, load_weights, save_weights
from mudakgpt.models.gpt import ModelConfig, Mudak, mudak_v1_config
from mudakgpt.nn import Linear
from mudakgpt.training import AdamW, train_step

ROOT = Path(__file__).resolve().parents[1]


class ModelTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.model = Mudak(ModelConfig(11, 8, 6, 2, 16, 2))
        self.x = np.array([1, 2, 3, 4])

    def test_causal_attention(self):
        full = self.model.forward(self.x)
        prefix = self.model.forward(self.x[:2])
        np.testing.assert_allclose(full[:2], prefix, atol=1e-12)

    def test_standalone_linear(self):
        layer = Linear(3, 5)
        self.assertEqual(layer.forward(np.ones((2, 3))).shape, (2, 5))
        self.assertEqual(layer.backward(np.ones((2, 5))).shape, (2, 3))

    def test_step_and_checkpoint(self):
        before = self.model.forward(self.x)
        optimizer = AdamW(self.model.parameters())
        loss = train_step(self.model, self.x, self.x + 1, optimizer)
        after = self.model.forward(self.x)
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(np.array_equal(before, after))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            save_weights(self.model, path)
            copy = load_model(path, vocab_size=11)
            self.assertEqual(copy.config, self.model.config)
            np.testing.assert_array_equal(after, copy.forward(self.x))
            with np.load(path) as archive:
                self.assertIn("backbone.blocks.0.attention.heads.0.query.weight", archive)

    def test_attention_gradient(self):
        from mudakgpt.training.loss import cross_entropy, cross_entropy_backward

        targets = self.x + 1
        self.model.backward(cross_entropy_backward(self.model.forward(self.x), targets))
        query = self.model.backbone.blocks[0].attention.heads[0].query
        eps = 1e-5
        original = query.weight[0, 0]
        query.weight[0, 0] = original + eps
        plus = cross_entropy(self.model.forward(self.x), targets)
        query.weight[0, 0] = original - eps
        minus = cross_entropy(self.model.forward(self.x), targets)
        self.assertAlmostEqual(query.grad_weight[0, 0], (plus - minus) / (2 * eps), places=7)

    def test_v1_legacy_weights(self):
        from mudakgpt.data import Tokenizer

        tokenizer = Tokenizer.load(str(ROOT / "tokenizer.json"))
        model = Mudak(mudak_v1_config(tokenizer.vocab_size, use_rope=False))
        load_weights(model, ROOT / "mudakV1.npz")
        restored = load_model(ROOT / "mudakV1.npz", tokenizer.vocab_size)
        self.assertFalse(restored.config.use_rope)
        np.testing.assert_array_equal(restored.forward(self.x), model.forward(self.x))
        self.assertEqual(len(model.parameters()), 74)
        self.assertTrue(np.isfinite(model.forward(tokenizer.encode("Привет"))).all())
