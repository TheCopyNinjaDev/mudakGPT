import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from mudakgpt.checkpoints import load_model, save_weights
from mudakgpt.checkpoints.gguf import export
from mudakgpt.models.gpt import ModelConfig, Mudak, mudak_v1_config
from mudakgpt.training import AdamW, train_step
from mudakgpt.training.loss import cross_entropy, cross_entropy_backward


class WeightTyingTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        self.config = ModelConfig(7, 4, 8, 2, 9, 1, ffn_type="swiglu", tie_weights=True)
        self.x = np.array([[1, 2, 1], [3, 1, 4]])
        self.y = np.array([[2, 1, 3], [1, 4, 5]])

    def test_both_gradient_paths_and_finite_differences(self):
        model = Mudak(self.config)
        embedding = model.backbone.token_embedding
        separate = Mudak(replace(self.config, tie_weights=False))
        for (weight, _), (other, _) in zip(model.backbone.parameters(), separate.backbone.parameters()):
            other[:] = weight
        separate.lm_head.weight[:] = embedding.weight.T
        for net in (model, separate):
            logits = net.forward(self.x)
            net.backward(cross_entropy_backward(logits, self.y))
        expected = separate.backbone.token_embedding.grad_weight + separate.lm_head.grad_weight.T
        np.testing.assert_allclose(embedding.grad_weight, expected, atol=1e-12)

        eps = 1e-6
        numeric = np.empty_like(embedding.weight)
        for i in np.ndindex(numeric.shape):
            original = embedding.weight[i]
            embedding.weight[i] = original + eps
            plus = cross_entropy(model.forward(self.x), self.y)
            embedding.weight[i] = original - eps
            minus = cross_entropy(model.forward(self.x), self.y)
            embedding.weight[i] = original
            numeric[i] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(embedding.grad_weight, numeric, atol=1e-7)

    def test_one_clipped_adamw_step(self):
        model = Mudak(self.config)
        embedding = model.backbone.token_embedding
        opt = AdamW(model.parameters(), lr=0.01, eps=1e-3)
        self.assertEqual(sum(np.shares_memory(w, embedding.weight) for w, _ in opt.parameters), 1)
        logits = model.forward(self.x)
        model.backward(cross_entropy_backward(logits, self.y))
        gradients = [g for _, g in model.backbone.parameters()] + [model.lm_head.grad_bias]
        norm = np.sqrt(sum(np.sum(g**2) for g in gradients))
        grad = embedding.grad_weight * 0.5
        before = embedding.weight.copy()
        expected = before - opt.lr * (grad / (np.abs(grad) + opt.eps) + opt.weight_decay * before)
        train_step(model, self.x, self.y, opt, max_grad_norm=norm / 2)
        np.testing.assert_allclose(embedding.grad_weight, grad, atol=1e-12)
        np.testing.assert_allclose(embedding.weight, expected, atol=1e-12)
        np.testing.assert_array_equal(model.lm_head.weight, embedding.weight.T)
        self.assertTrue(np.any(model.lm_head.bias))

    def test_parameter_savings_and_checkpoint(self):
        config = mudak_v1_config(7, norm_type="rmsnorm", ffn_type="swiglu", tie_weights=True)
        model = Mudak(config)
        separate = Mudak(replace(config, tie_weights=False))
        saved = sum(w.size for w, _ in separate.parameters()) - sum(w.size for w, _ in model.parameters())
        self.assertEqual(saved, config.vocab_size * config.embedding_dim)
        train_step(model, self.x, self.y, AdamW(model.parameters()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            save_weights(model, path)
            with np.load(path) as archive:
                self.assertIn("backbone.token_embedding.weight", archive.files)
                self.assertIn("lm_head.bias", archive.files)
                self.assertNotIn("lm_head.weight", archive.files)
            restored = load_model(path, config.vocab_size)
        self.assertEqual(restored.config, config)
        np.testing.assert_array_equal(restored.forward(self.x), model.forward(self.x))
        embedding = restored.backbone.token_embedding
        self.assertTrue(np.shares_memory(restored.lm_head.weight, embedding.weight))
        self.assertTrue(np.shares_memory(restored.lm_head.grad_weight, embedding.grad_weight))

    def test_old_named_checkpoint_defaults_to_separate_weights(self):
        model = Mudak(mudak_v1_config(7))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.npz"
            config = vars(model.config).copy()
            del config["tie_weights"]
            tensors = {name: w for name, w, _ in model.named_parameters()}
            np.savez(path, config=json.dumps(config), **tensors)
            restored = load_model(path, 7)
        self.assertFalse(restored.config.tie_weights)
        np.testing.assert_array_equal(restored.forward(self.x), model.forward(self.x))

    def test_gguf_rejects_tied_weights_before_writing(self):
        model = Mudak(mudak_v1_config(7, use_rope=False, tie_weights=True))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_weights(model, root / "mudakV1.npz")
            (root / "tokenizer.json").write_text(json.dumps({"vocab": list(range(7))}))
            with self.assertRaisesRegex(ValueError, "tied weights"):
                export(root)
            self.assertFalse((root / "mudakV1.gguf").exists())
