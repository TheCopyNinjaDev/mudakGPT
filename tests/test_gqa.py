import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mudakgpt.checkpoints import load_model, save_weights
from mudakgpt.checkpoints.gguf import export
from mudakgpt.models.gpt import Mudak, mudak_v1_config
from mudakgpt.nn import GroupedQueryAttention, MultiHeadAttention, RotaryEmbedding
from mudakgpt.training import AdamW, train_step


class GQATests(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)

    def test_repeated_mha_weights_and_gradient_sums(self):
        for shape, rope, offset in [((5, 8), None, 0), ((2, 5, 8), RotaryEmbedding(2, 9), 3)]:
            with self.subTest(shape=shape):
                layer = GroupedQueryAttention(8, 4, 2, rope)
                reference = MultiHeadAttention(8, 4, rope)
                # Map each projection to its independent copies in MHA.
                pairs = [(layer.output_linear, [reference.output_linear])]
                for i, (heads, kv) in enumerate(layer.kv_groups()):
                    copies = reference.heads[2 * i:2 * i + 2]
                    pairs.extend((h.query, [c.query]) for h, c in zip(heads, copies, strict=True))
                    pairs.append((kv.key, [c.key for c in copies]))
                    pairs.append((kv.value, [c.value for c in copies]))
                for source, copies in pairs:
                    for copy in copies:
                        copy.weight[:] = source.weight
                        copy.bias[:] = source.bias

                x = np.random.randn(*shape)
                grad = np.random.randn(*shape)
                np.testing.assert_allclose(layer.forward(x, offset), reference.forward(x, offset))
                np.testing.assert_allclose(layer.backward(grad), reference.backward(grad), atol=1e-12)
                for source, copies in pairs:
                    for attr in ("grad_weight", "grad_bias"):
                        expected = sum(getattr(c, attr) for c in copies)
                        np.testing.assert_allclose(getattr(source, attr), expected, atol=1e-12)

    def test_shared_projections_and_causal_mask(self):
        layer = GroupedQueryAttention(32, 4, 2)
        params = layer.parameters()
        self.assertEqual(len({id(w) for w, _ in params}), len(params))
        self.assertEqual(sum(w.size for w, _ in params), 3168)
        x = np.random.randn(2, 5, 32)
        for heads, kv in layer.kv_groups():
            self.assertEqual(len(heads), 2)
            for projection in (kv.key, kv.value):
                with patch.object(projection, "forward", wraps=projection.forward) as forward:
                    before = layer.forward(x)
                    forward.assert_called_once()
        x[:, -1] += 1
        np.testing.assert_array_equal(layer.forward(x)[:, :-1], before[:, :-1])

    def test_numerical_gradients(self):
        layer = GroupedQueryAttention(4, 2, 1, RotaryEmbedding(2, 6))
        x = np.random.randn(2, 3, 4)
        grad = np.random.randn(*x.shape)
        layer.forward(x, offset=2)
        dx = layer.backward(grad)
        eps = 1e-5
        for name, value, gradient in [("input", x, dx), *layer.named_parameters()]:
            numeric = np.empty_like(value)
            for i in np.ndindex(value.shape):
                original = value[i]
                value[i] = original + eps
                plus = layer.forward(x, offset=2)
                value[i] = original - eps
                minus = layer.forward(x, offset=2)
                value[i] = original
                numeric[i] = np.sum((plus - minus) * grad) / (2 * eps)
            np.testing.assert_allclose(gradient, numeric, atol=1e-8, err_msg=name)

    def test_config(self):
        for count in (None, 4):
            model = Mudak(mudak_v1_config(11, num_kv_heads=count))
            self.assertIsInstance(model.backbone.blocks[0].attention, MultiHeadAttention)
        for count in (0, -1, 3, 8, 1.5):
            with self.assertRaisesRegex(ValueError, "num_kv_heads"):
                Mudak(mudak_v1_config(11, num_kv_heads=count))

    def test_training_and_npz(self):
        config = mudak_v1_config(11, norm_type="rmsnorm", ffn_type="swiglu", num_kv_heads=2)
        model = Mudak(config)
        layer = model.backbone.blocks[0].attention
        self.assertIsInstance(layer, GroupedQueryAttention)
        x = np.array([[1, 2, 3], [4, 5, 6]])
        key = next(layer.kv_groups())[1].key
        before = key.weight.copy()
        loss = train_step(model, x, x + 1, AdamW(model.parameters()))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(np.array_equal(before, key.weight))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            save_weights(model, path)
            restored = load_model(path, 11)
            self.assertEqual(restored.config, config)
            np.testing.assert_array_equal(restored.forward(x), model.forward(x))

    def test_old_npz_without_kv_count(self):
        model = Mudak(mudak_v1_config(11))
        config = asdict(model.config)
        del config["num_kv_heads"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.npz"
            tensors = {name: w for name, w, _ in model.named_parameters()}
            np.savez(path, config=json.dumps(config), **tensors)
            restored = load_model(path, 11)
            x = np.arange(5)
            np.testing.assert_array_equal(restored.forward(x), model.forward(x))

    def test_gguf_rejects_gqa_before_writing(self):
        model = Mudak(mudak_v1_config(3, use_rope=False, num_kv_heads=2))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_weights(model, root / "mudakV1.npz")
            (root / "tokenizer.json").write_text(json.dumps({"vocab": ["a", "b", "c"]}))
            with self.assertRaisesRegex(ValueError, "GQA"):
                export(root)
            self.assertFalse((root / "mudakV1.gguf").exists())
