import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mudakgpt.checkpoints import load_model, save_weights
from mudakgpt.data import Tokenizer, split_dataset, tokenize_for_split
from mudakgpt.inference import generate
from mudakgpt.models.gpt import Mudak, mudak_v1_config
from mudakgpt.training import AdamW, train_step


class LongContextTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        self.config = mudak_v1_config(17, max_seq_len=128, norm_type="rmsnorm", ffn_type="swiglu")

    def test_default_and_invalid_lengths(self):
        self.assertEqual(mudak_v1_config(17).max_seq_len, 64)
        for length in (0, -1, True, 1.5):
            with self.subTest(length=length), self.assertRaises(ValueError):
                mudak_v1_config(17, max_seq_len=length)

    def test_corpus_split_before_windows(self):
        text = (Path(__file__).resolve().parents[1] / "data/train.txt").read_text(encoding="utf-8")
        with patch("mudakgpt.data.dataset.Tokenizer", wraps=Tokenizer) as fit:
            tokenizer, tokens = tokenize_for_split(text, train_ratio=0.8, num_merges=128)
        train_set, val_set = split_dataset(tokens, seq_len=128, train_ratio=0.8)
        prefix = "".join(p.strip() for p in fit.call_args.args[0].split("\n\n"))
        self.assertTrue(tokenizer.decode(train_set.tokens).startswith(prefix))
        self.assertEqual((len(train_set), len(val_set)), (838, 114))
        self.assertFalse(np.shares_memory(train_set.tokens, val_set.tokens))
        self.assertEqual(train_set[len(train_set) - 1][1][-1], tokens[965])
        self.assertEqual(val_set[0][0][0], tokens[966])
        with self.assertRaises(ValueError):
            split_dataset(np.arange(256), seq_len=128, train_ratio=0.5)

    def test_full_batch_update_and_restore(self):
        model = Mudak(self.config)
        x = np.arange(256).reshape(2, 128) % 17
        before = model.forward(x)
        self.assertEqual(before.shape, (2, 128, 17))
        loss = train_step(model, x, (x + 1) % 17, AdamW(model.parameters()))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(g).all() for _, g in model.parameters()))
        after = model.forward(x)
        self.assertFalse(np.array_equal(before, after))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.npz"
            save_weights(model, path)
            restored = load_model(path, 17)
            self.assertEqual(restored.config, self.config)
            np.testing.assert_array_equal(restored.forward(x), after)

    def test_rope_limit_and_sliding_generation(self):
        model = Mudak(self.config)
        tokens = np.arange(129) % 17
        with self.assertRaises(ValueError):
            model.forward(tokens)
        model.forward(tokens[:127], offset=1)
        with self.assertRaises(ValueError):
            model.forward(tokens[:128], offset=1)
        with patch.object(model, "forward", wraps=model.forward) as forward:
            result = generate(model, tokens, max_new_tokens=2, eos_token_id=-1)
        self.assertEqual(len(result), 131)
        self.assertEqual(forward.call_count, 2)
        for i, call in enumerate(forward.call_args_list):
            np.testing.assert_array_equal(call.args[0], result[i + 1:i + 129])
