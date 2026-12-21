import unittest

import numpy as np

from mudakgpt.models.gpt import ModelConfig, Mudak
from mudakgpt.training import AdamW, clip_grad_norm, train_step


class ClippingTests(unittest.TestCase):
    def test_shared_scale_across_layers(self):
        grads = [np.array([3.0]), np.array([[0.0, 4.0]])]
        params = [(np.ones_like(g), g) for g in grads]
        self.assertEqual(clip_grad_norm(params, 2.5), 5.0)
        np.testing.assert_array_equal(grads[0], [1.5])
        np.testing.assert_array_equal(grads[1], [[0.0, 2.0]])
        for weight, _ in params:
            np.testing.assert_array_equal(weight, np.ones_like(weight))

    def test_small_and_zero_gradients_unchanged(self):
        for value in (0.0, 0.01, 1.0):
            grad = np.array([value])
            self.assertEqual(clip_grad_norm([(np.ones(1), grad)], 1.0), value)
            np.testing.assert_array_equal(grad, [value])

    def test_invalid_values(self):
        for limit in (0.0, -1.0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                clip_grad_norm([], limit)
        for value in (np.inf, np.nan):
            with self.assertRaises(FloatingPointError):
                clip_grad_norm([(np.ones(1), np.array([value]))], 1.0)

    def test_adam_receives_clipped_batch_gradients(self):
        np.random.seed(1)
        model = Mudak(ModelConfig(11, 8, 6, 2, 16, 1))
        optimizer = AdamW(model.parameters())
        x = np.array([[1, 2, 3], [2, 3, 4]])
        train_step(model, x, x + 1, optimizer, max_grad_norm=0.1)
        moment_norm = np.linalg.norm(np.concatenate([m.ravel() for m in optimizer.m]))
        self.assertAlmostEqual(moment_norm, (1 - optimizer.beta1) * 0.1)
