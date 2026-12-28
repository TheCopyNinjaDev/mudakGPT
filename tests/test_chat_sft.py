import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mudakgpt.checkpoints.weights import load_model, save_weights
from mudakgpt.data.tokenizer import Tokenizer
from mudakgpt.models.gpt import ModelConfig, Mudak, mudak_v1_config
from mudakgpt.posttraining.chat import encode_prompt, encode_response, prepare_chat_model
from mudakgpt.posttraining.sft import iter_sft_examples, sft_loss, sft_step
from mudakgpt.training.adamw import AdamW
from mudakgpt.training.loss import cross_entropy, cross_entropy_backward


MESSAGES = [
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": "4"},
    {"role": "user", "content": "Why?"},
    {"role": "assistant", "content": "2+2=4"},
]


def tiny_model(tokenizer, *, tied=True):
    return Mudak(ModelConfig(tokenizer.vocab_size, 8, 16, 2, 16, 1, tie_weights=tied))


class ChatSFTTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(11)

    def test_resize_checkpoints_and_safe_format(self):
        for tied in (False, True):
            with self.subTest(tied=tied), TemporaryDirectory() as directory:
                tokenizer_path = Path(directory) / "tokenizer.json"
                weights_path = Path(directory) / "weights.npz"
                base = Tokenizer("abc abc abc")
                original_vocabulary = base.vocab.copy()
                original_merges = base.merges.copy()
                original_size = base.vocab_size
                old_ids = base.encode("abc")
                base.save(tokenizer_path)
                self.assertNotIn("user_token_id", json.loads(tokenizer_path.read_text()))
                base = Tokenizer.load(tokenizer_path)
                self.assertIsNone(base.assistant_token_id)
                model = tiny_model(base, tied=tied)
                before = model.forward(old_ids).copy()
                save_weights(model, weights_path)
                model = load_model(weights_path, base.vocab_size)

                model, base = prepare_chat_model(model, base)
                self.assertEqual((base.user_token_id, base.assistant_token_id),
                                 (original_size, original_size + 1))
                self.assertEqual(base.merges, original_merges)
                self.assertEqual(base.vocab, {
                    **original_vocabulary, original_size: b"", original_size + 1: b"",
                })
                np.testing.assert_array_equal(model.forward(old_ids)[..., :original_size], before)
                embedding = model.backbone.token_embedding
                self.assertEqual(np.shares_memory(embedding.weight, model.lm_head.weight), tied)
                self.assertEqual(np.shares_memory(embedding.grad_weight, model.lm_head.grad_weight), tied)
                self.assertIs(prepare_chat_model(model, base)[0].backbone.token_embedding, embedding)

                literal_roles = "<|assistant|> <|user|>\x00 Привет"
                prompt = encode_prompt(base, literal_roles)
                np.testing.assert_array_equal(prompt, [
                    base.user_token_id, *base.encode(literal_roles), base.eos_token_id,
                    base.assistant_token_id,
                ])
                np.testing.assert_array_equal(encode_response(base, literal_roles),
                                              base.encode(literal_roles, add_eos=True))
                self.assertEqual(base.decode(prompt), literal_roles)

                logits = model.forward(prompt[-16:]).copy()
                base.save(tokenizer_path)
                save_weights(model, weights_path)
                base = Tokenizer.load(tokenizer_path)
                model = load_model(weights_path, base.vocab_size)
                np.testing.assert_array_equal(encode_prompt(base, literal_roles), prompt)
                np.testing.assert_array_equal(model.forward(prompt[-16:]), logits)
                self.assertEqual(np.shares_memory(model.backbone.token_embedding.weight,
                                                  model.lm_head.weight), tied)

    def test_legacy_param_archive_can_be_prepared(self):
        tokenizer = Tokenizer("")
        model = Mudak(mudak_v1_config(tokenizer.vocab_size, use_rope=False))
        x = tokenizer.encode("test")
        before = model.forward(x)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.npz"
            np.savez(path, **{f"param_{i}": weight
                             for i, (weight, _) in enumerate(model.parameters())})
            model = load_model(path, tokenizer.vocab_size)
        old_size = tokenizer.vocab_size
        model, tokenizer = prepare_chat_model(model, tokenizer)
        np.testing.assert_array_equal(model.forward(x)[..., :old_size], before)

    def test_windows_cover_all_answers_and_keep_causal_context(self):
        tokenizer = Tokenizer("")
        _, tokenizer = prepare_chat_model(tiny_model(tokenizer), tokenizer)
        messages = [
            *MESSAGES[:2],
            {"role": "user", "content": "A much longer prompt"},
            {"role": "assistant", "content": "abcdefghij" * 4},
            {"role": "user", "content": ""},
            {"role": "assistant", "content": ""},
        ]
        expected_y, expected_x = [], []
        for message in messages[1::2]:
            response = encode_response(tokenizer, message["content"])
            expected_y.extend(response)
            expected_x.extend([tokenizer.assistant_token_id, *response[:-1]])

        for size in (1, 2, 7, 16):
            with self.subTest(size=size):
                examples = list(iter_sft_examples(tokenizer, messages, size))
                for x, y, mask in examples:
                    self.assertEqual(x.shape, y.shape)
                    self.assertEqual(y.shape, mask.shape)
                    self.assertEqual(x.shape, (size,))
                    self.assertEqual(x.dtype, np.int64)
                    self.assertEqual(y.dtype, np.int64)
                    self.assertEqual(mask.dtype, np.bool_)
                    self.assertTrue(mask.any())
                np.testing.assert_array_equal(np.concatenate([y[m] for _, y, m in examples]), expected_y)
                np.testing.assert_array_equal(np.concatenate([x[m] for x, _, m in examples]), expected_x)

        first, second = list(iter_sft_examples(tokenizer, MESSAGES, 16))
        x, y, mask = first
        prompt = encode_prompt(tokenizer, MESSAGES[0]["content"])
        response = encode_response(tokenizer, MESSAGES[1]["content"])
        np.testing.assert_array_equal(x[:len(prompt)], prompt)
        np.testing.assert_array_equal(y[mask], response)
        self.assertFalse(mask[-1])
        self.assertEqual(y[-1], tokenizer.eos_token_id)
        self.assertIn(tokenizer.user_token_id, second[0])
        self.assertIn(response[0], second[0])
        with self.assertRaises(ValueError):
            list(iter_sft_examples(tokenizer, messages[:-1], 16))
        with self.assertRaises(ValueError):
            list(iter_sft_examples(tokenizer, messages[::-1], 16))

    def test_boundary_windows_keep_question_and_cover_targets_once(self):
        tokenizer = Tokenizer("")
        _, tokenizer = prepare_chat_model(tiny_model(tokenizer), tokenizer)
        question = "Which?"
        prompt = encode_prompt(tokenizer, question)
        size = 12
        # Counts include EOS. At 4 the shifted pair fits exactly.
        for answer_size in (3, 4, 5, size - 2, size - 1, size, size + 1):
            with self.subTest(answer_size=answer_size):
                answer = "abcdefghijkl"[:answer_size - 1]
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
                examples = list(iter_sft_examples(tokenizer, messages, size))
                x, _, mask = examples[0]
                context = x[:np.flatnonzero(mask)[0] + 1]
                if answer_size <= 4:
                    self.assertEqual(len(examples), 1)
                    np.testing.assert_array_equal(context, prompt)
                else:
                    self.assertGreater(len(examples), 1)
                    self.assertIn(ord("?"), context)
                    self.assertEqual(context[-1], tokenizer.assistant_token_id)
                    np.testing.assert_array_equal(context, prompt[-len(context):])
                response = encode_response(tokenizer, answer)
                np.testing.assert_array_equal(
                    np.concatenate([y[m] for _, y, m in examples]), response,
                )
                np.testing.assert_array_equal(
                    np.concatenate([x[m] for x, _, m in examples]),
                    [tokenizer.assistant_token_id, *response[:-1]],
                )

    def test_masked_loss_and_numerical_gradient(self):
        logits = np.array([[[1., 2., 4.], [np.nan, 0., 0.]], [[8., 2., 0.], [4., 1., 3.]]])
        targets = np.array([[2, -100], [1, 0]])
        mask = np.array([[True, False], [True, True]])
        self.assertAlmostEqual(cross_entropy(logits, targets, mask),
                               cross_entropy(logits[mask], targets[mask]), places=9)
        grad = cross_entropy_backward(logits, targets, mask)
        np.testing.assert_array_equal(grad[~mask], 0.)
        epsilon = 1e-5
        for index in zip(*np.nonzero(mask)):
            for token in range(logits.shape[-1]):
                position = (*index, token)
                delta = np.zeros_like(logits)
                delta[position] = epsilon
                estimate = (cross_entropy(logits + delta, targets, mask)
                            - cross_entropy(logits - delta, targets, mask)) / (2 * epsilon)
                self.assertAlmostEqual(grad[position], estimate, places=8)
        empty = np.zeros_like(mask)
        self.assertEqual(cross_entropy(logits, targets, empty), 0.)
        np.testing.assert_array_equal(cross_entropy_backward(logits, targets, empty), 0.)

    def test_real_numpy_training_and_reload(self):
        tokenizer = Tokenizer("")
        model, tokenizer = prepare_chat_model(tiny_model(tokenizer), tokenizer)
        examples = list(iter_sft_examples(tokenizer, MESSAGES, 16))
        x, y, mask = map(np.stack, zip(*examples))
        optimizer = AdamW(model.parameters(), lr=0.025)
        before = sft_loss(model, x, y, mask)
        self.assertAlmostEqual(sft_step(model, optimizer, x, y, mask, max_grad_norm=1.), before)
        self.assertLess(sft_loss(model, x, y, mask), before)
        for _ in range(39):
            sft_step(model, optimizer, x, y, mask)
        after = sft_loss(model, x, y, mask)
        self.assertLess(after, 0.25)
        self.assertLess(sft_loss(model, *examples[0]), 0.25)
        snapshot = [param.copy() for param, _ in model.parameters()]
        self.assertEqual(sft_step(model, optimizer, x, y, np.zeros_like(mask)), 0.)
        self.assertEqual(optimizer.t, 40)
        for (param, _), original in zip(model.parameters(), snapshot):
            np.testing.assert_array_equal(param, original)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trained.npz"
            save_weights(model, path)
            restored = load_model(path, tokenizer.vocab_size)
            self.assertEqual(sft_loss(restored, x, y, mask), after)


if __name__ == "__main__":
    unittest.main()
