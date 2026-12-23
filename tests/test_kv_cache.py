import unittest
from unittest.mock import patch

import numpy as np

from mudakgpt.inference import generate
from mudakgpt.inference.kv_cache import KVCache
from mudakgpt.models.gpt import ModelConfig, Mudak


class KVCacheTests(unittest.TestCase):
    def setUp(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(123)

    def model(self, rope=True, window=8):
        return Mudak(ModelConfig(
            vocab_size=32, embedding_dim=16, max_seq_len=window, num_heads=4,
            hidden_dim=24, num_layers=2, use_rope=rope,
            norm_type="rmsnorm" if rope else "layernorm",
            ffn_type="swiglu" if rope else "gelu",
        ))

    def test_prefill_is_causal_and_each_decode_matches_full_prefix(self):
        tokens = np.arange(8)
        for rope in (False, True):
            with self.subTest(rope=rope):
                model = self.model(rope)
                cache = KVCache(model)
                prompt = cache.forward(tokens[:4])
                for end in range(1, 9):
                    logits = prompt[end - 1] if end <= 4 else cache.forward(tokens[end - 1:end])[-1]
                    expected = model.forward(tokens[:end])[-1]
                    np.testing.assert_allclose(logits, expected, rtol=1e-10, atol=1e-10)

    def test_seeded_generation_across_window_and_independent_requests(self):
        for rope in (False, True):
            model = self.model(rope)
            for size in (3, 8, 11, 1):
                with self.subTest(rope=rope, size=size):
                    tokens = np.arange(size)
                    np.random.seed(42)
                    expected = generate(model, tokens, 12, -1, use_cache=False)
                    np.random.seed(42)
                    np.testing.assert_array_equal(generate(model, tokens, 12, -1), expected)

    def test_full_and_oversized_prompts_skip_cache(self):
        model = self.model(window=128)
        for size in (128, 129):
            with (
                self.subTest(size=size),
                patch("mudakgpt.inference.generation.KVCache", wraps=KVCache) as cache,
                patch.object(model, "forward", wraps=model.forward) as forward,
            ):
                tokens = np.arange(size) % model.config.vocab_size
                result = generate(model, tokens, 2, -1)
                cache.assert_not_called()
                self.assertEqual(forward.call_count, 2)
                for step, call in enumerate(forward.call_args_list):
                    np.testing.assert_array_equal(call.args[0], result[:size + step][-128:])

    def test_eos_is_not_appended(self):
        model = self.model()
        tokens = np.array([3, 4])
        with patch("numpy.random.choice", side_effect=[5, 0]) as choice:
            np.testing.assert_array_equal(generate(model, tokens, 8, 0), [3, 4, 5])
            self.assertEqual(choice.call_count, 2)

    def test_positions_processed_by_first_key_projection(self):
        model = self.model(window=64)
        key = model.backbone.blocks[0].attention.heads[0].key

        def lengths(use_cache, size, steps):
            with patch.object(key, "forward", wraps=key.forward) as forward:
                np.random.seed(42)
                generate(model, np.arange(size) % 32, steps, -1, use_cache=use_cache)
                return [len(call.args[0]) for call in forward.call_args_list]

        self.assertEqual(lengths(False, 16, 32), list(range(16, 48)))
        self.assertEqual(lengths(True, 16, 32), [16] + [1] * 31)
        self.assertEqual(lengths(True, 63, 4), [63, 1, 64, 64])
