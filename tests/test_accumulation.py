import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import numpy as np

from mudakgpt.data import Dataset
from mudakgpt.models.gpt import ModelConfig, Mudak
from mudakgpt.training import AdamW, clip_grad_norm, train, train_step
from mudakgpt.training.loss import cross_entropy_backward


class AccumulationTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.model = Mudak(ModelConfig(13, 8, 6, 2, 16, 2))
        # 21 windows: one group of 4 x 3 and a tail of 3 x 3.
        self.dataset = Dataset(np.arange(25) % 13, seq_len=4)

    def test_backward_adds_and_zero_grad_resets_all_layers(self):
        x, y = self.dataset[0]
        self.model.backward(cross_entropy_backward(self.model.forward(x), y))
        first = [g.copy() for _, g in self.model.parameters()]
        self.model.backward(cross_entropy_backward(self.model.forward(x), y))
        for (_, g), expected in zip(self.model.parameters(), first, strict=True):
            np.testing.assert_allclose(g, 2 * expected, atol=1e-14)
        self.model.zero_grad()
        for _, g in self.model.parameters():
            self.assertFalse(g.any())

    def test_unequal_microbatches_match_large_batch(self):
        # 20 windows: [3,3,3,3] and [3,3,2]. Weight the last two by token count.
        dataset = Dataset(self.dataset.tokens[:-1], seq_len=4)
        reference = deepcopy(self.model)
        expected = AdamW(reference.parameters())
        actual = AdamW(self.model.parameters())
        losses = train(reference, dataset, expected, epochs=2, batch_size=12)
        history = train(self.model, dataset, actual, epochs=2, batch_size=3, accumulation_steps=4)
        np.testing.assert_allclose(history, losses, atol=1e-11)
        self.assertEqual(actual.t, 4)
        for (w, g), (w0, g0) in zip(self.model.parameters(), reference.parameters(), strict=True):
            np.testing.assert_allclose(w, w0, atol=1e-10)
            np.testing.assert_allclose(g, g0, atol=1e-10)
        for m, m0 in zip(actual.m, expected.m, strict=True):
            np.testing.assert_allclose(m, m0, atol=1e-10)

    def test_clipping_and_schedule_once_per_group(self):
        schedule = Mock(return_value=0.001)
        optimizer = AdamW(self.model.parameters(), lr=schedule)
        with patch.object(self.model, "zero_grad", wraps=self.model.zero_grad) as reset, \
             patch.object(self.model, "backward", wraps=self.model.backward) as backward, \
             patch("mudakgpt.training.trainer.clip_grad_norm", wraps=clip_grad_norm) as clip:
            train(self.model, self.dataset, optimizer, epochs=1, batch_size=3,
                  accumulation_steps=4, max_grad_norm=0.1)
        self.assertEqual(backward.call_count, 7)
        self.assertEqual((reset.call_count, clip.call_count, optimizer.t), (2, 2, 2))
        self.assertEqual([call.args[0] for call in schedule.call_args_list], [1, 2])
        norm = np.linalg.norm(np.concatenate([g.ravel() for _, g in self.model.parameters()]))
        self.assertAlmostEqual(norm, 0.1)

    def test_standalone_step_clears_stale_gradients(self):
        optimizer = AdamW(self.model.parameters(), lr=0)
        x, y = self.dataset[0]
        train_step(self.model, x, y, optimizer)
        expected = [g.copy() for _, g in self.model.parameters()]
        train_step(self.model, x, y, optimizer)
        for (_, g), g0 in zip(self.model.parameters(), expected, strict=True):
            np.testing.assert_array_equal(g, g0)

    def test_invalid_steps(self):
        optimizer = AdamW(self.model.parameters())
        for steps in (0, -1):
            with self.assertRaises(ValueError):
                train(self.model, self.dataset, optimizer, epochs=1, accumulation_steps=steps)
        self.assertEqual(optimizer.t, 0)
