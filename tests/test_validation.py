import unittest
from unittest.mock import patch

import numpy as np

from mudakgpt.data import Dataset, Tokenizer, split_dataset, tokenize_for_split
from mudakgpt.models.gpt import ModelConfig, Mudak
from mudakgpt.training import AdamW, evaluate, train
from mudakgpt.training.loss import cross_entropy


class ValidationTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.model = Mudak(ModelConfig(13, 8, 6, 2, 16, 1))
        self.dataset = Dataset(np.arange(11), seq_len=4)

    def test_split_precedes_windowing(self):
        train_set, val_set = split_dataset(np.arange(103), seq_len=4)
        self.assertEqual((len(train_set), len(val_set)), (88, 7))
        self.assertEqual(train_set[len(train_set) - 1][1][-1], 91)
        self.assertEqual(val_set[0][0][0], 92)
        with self.assertRaises(ValueError):
            split_dataset(np.arange(40), seq_len=4)

    def test_bpe_prefix_stays_inside_training_tokens(self):
        # Cyrillic needs two bytes per character, but the ASCII suffix needs one.
        text = "абвгдежзиклмнопрстуфхцчшщ" + "xy" * 10
        with patch("mudakgpt.data.dataset.Tokenizer", wraps=Tokenizer) as fit:
            tokenizer, tokens = tokenize_for_split(text, train_ratio=0.6, num_merges=1)
        train_set, _ = split_dataset(tokens, seq_len=3, train_ratio=0.6)
        self.assertTrue(tokenizer.decode(train_set.tokens).startswith(fit.call_args.args[0]))

    def test_token_weighting_and_no_updates(self):
        expected = np.mean([cross_entropy(self.model.forward(x), y) for x, y in self.dataset])
        before = [(w.copy(), g.copy()) for w, g in self.model.parameters()]
        with patch.object(self.model, "backward", side_effect=AssertionError), \
             patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            self.assertAlmostEqual(evaluate(self.model, self.dataset, 3), expected)
            self.assertEqual([call.args[0].shape for call in forward.call_args_list],
                             [(3, 4), (3, 4), (1, 4)])
        for batch_size in (1, 7, 16):
            self.assertAlmostEqual(evaluate(self.model, self.dataset, batch_size), expected)
        for (w, g), (w0, g0) in zip(self.model.parameters(), before, strict=True):
            np.testing.assert_array_equal(w, w0)
            np.testing.assert_array_equal(g, g0)

    def test_empty_validation(self):
        with self.assertRaises(ValueError):
            evaluate(self.model, Dataset(np.arange(4), 4), 2)

    def test_validation_does_not_advance_optimizer(self):
        optimizer = AdamW(self.model.parameters())
        val_set = Dataset(np.arange(5, 13), 4)
        val_history = []
        history = train(self.model, self.dataset, optimizer, epochs=2, batch_size=3,
                        val_dataset=val_set, val_history=val_history)
        self.assertEqual(optimizer.t, 6)
        self.assertEqual((len(history), len(val_history)), (2, 2))
        self.assertAlmostEqual(val_history[-1], evaluate(self.model, val_set, 1))
