import unittest

import numpy as np

from mudakgpt.data import Dataset
from mudakgpt.data.batches import iter_batches
from mudakgpt.models.gpt import ModelConfig, Mudak
from mudakgpt.training import AdamW, train
from mudakgpt.training.loss import cross_entropy, cross_entropy_backward


class BatchTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        self.model = Mudak(ModelConfig(13, 8, 6, 2, 16, 2))
        self.dataset = Dataset(np.arange(11), seq_len=4)

    def test_batch_matches_individual_sequences(self):
        x = np.array([[1, 2, 1, 4], [3, 5, 1, 2], [4, 2, 2, 3]])
        y = x + 1
        outputs, gradients, losses = [], [], []
        for tokens, targets in zip(x, y):
            self.model.zero_grad()
            logits = self.model.forward(tokens)
            outputs.append(logits)
            losses.append(cross_entropy(logits, targets))
            self.model.backward(cross_entropy_backward(logits, targets))
            gradients.append([g.copy() for _, g in self.model.parameters()])

        self.model.zero_grad()
        logits = self.model.forward(x)
        np.testing.assert_allclose(logits, outputs, atol=1e-12)
        self.assertAlmostEqual(cross_entropy(logits, y), np.mean(losses))
        self.model.backward(cross_entropy_backward(logits, y))
        for (name, _, grad), parts in zip(self.model.named_parameters(), zip(*gradients), strict=True):
            np.testing.assert_allclose(grad, np.mean(parts, axis=0), atol=1e-12, err_msg=name)

    def test_shuffle_and_tail(self):
        batches = list(iter_batches(self.dataset, 3, shuffle=True))
        self.assertEqual([len(x) for x, _ in batches], [3, 3, 1])
        starts = np.concatenate([x[:, 0] for x, _ in batches])
        np.testing.assert_array_equal(np.sort(starts), np.arange(7))
        self.assertFalse(np.array_equal(starts, np.arange(7)))
        for x, y in batches:
            np.testing.assert_array_equal(y, x + 1)

    def test_loss_weights_tail_by_token_count(self):
        optimizer = AdamW(self.model.parameters(), lr=0)
        expected = np.mean([cross_entropy(self.model.forward(x), y) for x, y in self.dataset])
        history = train(self.model, self.dataset, optimizer, epochs=2, batch_size=3)
        self.assertEqual(optimizer.t, 6)
        np.testing.assert_allclose(history, [expected, expected])

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            list(iter_batches(self.dataset, 0))
