import unittest

import numpy as np

from mudakgpt.data import Dataset
from mudakgpt.models.gpt import ModelConfig, Mudak
from mudakgpt.training import AdamW, WarmupCosineLR, train


class SchedulerTests(unittest.TestCase):
    def test_linear_warmup_and_cosine_decay(self):
        lr = WarmupCosineLR(total_steps=8, warmup_steps=4, peak_lr=1.0, min_lr=0.1)
        self.assertEqual([lr(i) for i in range(1, 5)], [0.25, 0.5, 0.75, 1.0])
        self.assertAlmostEqual(lr(5), 0.55 + 0.45 / np.sqrt(2))
        self.assertAlmostEqual(lr(6), 0.55)
        self.assertEqual(lr(8), 0.1)
        self.assertEqual(lr(9), 0.1)

    def test_no_warmup(self):
        lr = WarmupCosineLR(total_steps=3, warmup_steps=0, peak_lr=1.0, min_lr=0.0)
        np.testing.assert_allclose([lr(1), lr(2), lr(3)], [1.0, 0.5, 0.0])

    def test_invalid_settings(self):
        for total, warmup, peak, minimum in [
            (0, 0, 1, 0), (5, -1, 1, 0), (5, 5, 1, 0),
            (5, 1, 0.1, 1), (5, 1, np.nan, 0), (5, 1, 1, -1),
        ]:
            with self.assertRaises(ValueError):
                WarmupCosineLR(total_steps=total, warmup_steps=warmup, peak_lr=peak, min_lr=minimum)

    def test_rate_applies_to_current_update(self):
        weight = np.array([1.0])
        lr = WarmupCosineLR(total_steps=3, warmup_steps=2, peak_lr=0.2, min_lr=0.01)
        optimizer = AdamW([(weight, np.ones(1))], lr=lr, weight_decay=0, eps=0)
        for expected in [0.9, 0.7, 0.69]:
            optimizer.step()
            self.assertAlmostEqual(weight.item(), expected)

    def test_partial_batches_and_continuation(self):
        model = Mudak(ModelConfig(13, 8, 6, 2, 16, 1))
        dataset = Dataset(np.arange(11), seq_len=4)
        lr = WarmupCosineLR(total_steps=6, warmup_steps=3, peak_lr=0.001, min_lr=0.0001)
        optimizer = AdamW(model.parameters(), lr=lr)
        for expected in (0.001, 0.0001):
            train(model, dataset, optimizer, epochs=1, batch_size=3, max_grad_norm=3.0)
            self.assertEqual(optimizer.lr, expected)
        self.assertEqual(optimizer.t, 6)
