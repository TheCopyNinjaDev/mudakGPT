import unittest

import numpy as np

from mudakgpt.nn import RotaryEmbedding


class RotaryEmbeddingTests(unittest.TestCase):
    def test_rotation_tables(self):
        rope = RotaryEmbedding(head_dim=8, max_seq_len=64)
        self.assertEqual(rope.cos.shape, (64, 4))
        self.assertEqual(rope.sin.shape, (64, 4))
        np.testing.assert_array_equal(rope.cos[0], np.ones(4))
        np.testing.assert_array_equal(rope.sin[0], np.zeros(4))
        angles = [3.0, 0.3, 0.03, 0.003]
        np.testing.assert_allclose(rope.cos[3], np.cos(angles))
        np.testing.assert_allclose(rope.sin[3], np.sin(angles))

    def test_custom_base(self):
        rope = RotaryEmbedding(head_dim=4, max_seq_len=3, base=16.0)
        np.testing.assert_allclose(rope.sin[2], np.sin([2.0, 0.5]))

    def test_odd_head_dim(self):
        with self.assertRaisesRegex(ValueError, "even"):
            RotaryEmbedding(head_dim=5, max_seq_len=64)

    def test_preserves_norm_and_position_zero(self):
        rope = RotaryEmbedding(8, 64)
        x = np.random.default_rng(42).normal(size=(2, 16, 8))
        original = x.copy()
        y = rope.forward(x)
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(y[:, 0], x[:, 0])
        np.testing.assert_allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1))

    def test_pair_order_and_direction(self):
        rope = RotaryEmbedding(4, 2, base=16.0)
        x = np.array([[1, 0, 0, 1]])
        expected = [[np.cos(1), np.sin(1), -np.sin(0.25), np.cos(0.25)]]
        np.testing.assert_allclose(rope.forward(x, offset=1), expected)

    def test_incremental_positions_match_full_sequence(self):
        rope = RotaryEmbedding(8, 5)
        x = np.random.default_rng(5).normal(size=(2, 5, 8)).astype(np.float32)
        y = rope.forward(x)
        self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_array_equal(rope.forward(x[:, 4:], offset=4), y[:, 4:])
        np.testing.assert_array_equal(rope.forward(x[:, 1:4], offset=1), y[:, 1:4])

    def test_backward_is_inverse_and_adjoint(self):
        rope = RotaryEmbedding(8, 16)
        rng = np.random.default_rng(3)
        x = rng.normal(size=(2, 7, 8))
        dy = rng.normal(size=x.shape)
        y = rope.forward(x, offset=9)
        dx = rope.backward(dy, offset=9)
        np.testing.assert_allclose(rope.backward(y, offset=9), x, atol=1e-14)
        np.testing.assert_allclose(np.sum(y * dy), np.sum(x * dx), atol=1e-14)

    def test_invalid_positions_and_dimensions(self):
        rope = RotaryEmbedding(8, 4)
        for rotate in (rope.forward, rope.backward):
            for offset in (-1, 3, 4):
                with self.assertRaises(ValueError):
                    rotate(np.ones((2, 8)), offset=offset)
            with self.assertRaises(ValueError):
                rotate(np.ones((2, 6)))


class RotaryAttentionTests(unittest.TestCase):
    def test_only_query_and_key_rotate(self):
        from mudakgpt.nn import SelfAttention

        rope = RotaryEmbedding(4, 8)
        head = SelfAttention(4, 4, rope=rope)
        for projection in (head.query, head.key, head.value):
            projection.weight[:] = np.eye(4)
        x = np.random.default_rng(1).normal(size=(2, 5, 4))
        head.forward(x, offset=3)
        rotated = rope.forward(x, offset=3)
        np.testing.assert_allclose(head.Q, rotated)
        np.testing.assert_allclose(head.K, rotated)
        np.testing.assert_allclose(head.V, x)

    def test_attention_gradients_with_offset(self):
        from mudakgpt.nn import SelfAttention

        rng = np.random.default_rng(2)
        head = SelfAttention(4, 4, rope=RotaryEmbedding(4, 8))
        x = rng.normal(size=(2, 3, 4))
        dy = rng.normal(size=x.shape)
        head.forward(x, offset=2)
        dx = head.backward(dy)
        eps = 1e-6
        for variable, grad in [(x, dx), *head.parameters()]:
            for idx in np.ndindex(variable.shape):
                original = variable[idx]
                variable[idx] = original + eps
                plus = np.sum(head.forward(x, offset=2) * dy)
                variable[idx] = original - eps
                minus = np.sum(head.forward(x, offset=2) * dy)
                variable[idx] = original
                np.testing.assert_allclose(grad[idx], (plus - minus) / (2 * eps), atol=1e-7)

    def test_backbone_shares_rope_without_trainable_positions(self):
        from mudakgpt.models.gpt import ModelConfig, Mudak

        model = Mudak(ModelConfig(11, 8, 8, 2, 16, 2, norm_type="rmsnorm"))
        heads = [head for block in model.backbone.blocks for head in block.attention.heads]
        self.assertIsInstance(heads[0].rope, RotaryEmbedding)
        self.assertTrue(all(head.rope is heads[0].rope for head in heads))
        self.assertFalse(any("position_embedding" in key for key, _, _ in model.named_parameters()))
        x = np.array([[1, 2, 3], [2, 3, 4]])
        np.testing.assert_allclose(model.forward(x), model.forward(x, offset=5), atol=1e-12)
        with self.assertRaises(ValueError):
            model.forward(x, offset=6)
