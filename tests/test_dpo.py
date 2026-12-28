import math
import unittest
from copy import deepcopy

import numpy as np

from mudakgpt.models.gpt.config import ModelConfig
from mudakgpt.models.gpt.model import Mudak
from mudakgpt.posttraining.dpo import dpo_loss, dpo_step
from mudakgpt.training.adamw import AdamW


def ids(*tokens):
    return np.array(tokens, dtype=np.int64)


class DPOTest(unittest.TestCase):
    def setUp(self):
        self.model = Mudak(ModelConfig(9, 8, 4, 2, 12, 1))
        self.reference = deepcopy(self.model)
        self.prompt = ids(1, 3, 0, 2)
        self.chosen = ids(4, 5, 6, 0)
        self.rejected = ids(7, 0)
        self.pair = self.prompt, self.chosen, self.rejected
        self.optimizer = AdamW(self.model.parameters(), lr=0.002, weight_decay=0)

    def test_one_step_increases_margin_and_preserves_reference(self):
        frozen = [(weight.copy(), grad.copy()) for weight, grad in self.reference.parameters()]
        self.assertAlmostEqual(dpo_loss(self.model, self.reference, *self.pair), math.log(2))
        before = dpo_step(self.model, self.reference, self.optimizer, *self.pair, max_grad_norm=0.01)
        self.assertAlmostEqual(before, math.log(2))
        self.assertEqual(self.optimizer.t, 1)
        self.assertLess(dpo_loss(self.model, self.reference, *self.pair), before)
        norm = np.sqrt(sum(np.square(grad).sum() for _, grad in self.model.parameters()))
        self.assertAlmostEqual(norm, 0.01)
        for (weight, grad), (old_weight, old_grad) in zip(self.reference.parameters(), frozen):
            np.testing.assert_array_equal(weight, old_weight)
            np.testing.assert_array_equal(grad, old_grad)

    def test_gradient_matches_central_differences(self):
        self.model.lm_head.bias[7] += 0.3
        self.optimizer.lr = 0
        dpo_step(self.model, self.reference, self.optimizer, *self.pair, beta=0.4)
        epsilon = 1e-6
        for weight, grad in self.model.parameters():
            pos = np.unravel_index(np.abs(grad).argmax(), grad.shape)
            base = weight[pos]
            weight[pos] = base + epsilon
            upper = dpo_loss(self.model, self.reference, *self.pair, beta=0.4)
            weight[pos] = base - epsilon
            lower = dpo_loss(self.model, self.reference, *self.pair, beta=0.4)
            weight[pos] = base
            self.assertAlmostEqual(grad[pos], (upper - lower) / (2 * epsilon), places=6)

    def test_manual_score_excludes_prompt_and_includes_each_eos(self):
        self.model.lm_head.bias[[0, 4, 7]] += [1.2, -0.4, 0.6]
        prompt = self.prompt[:2]

        def hand_score(model, answer):
            history = list(prompt)
            total = 0
            for token in answer:
                logits = model.forward(ids(*history[-4:]))[-1]
                total += logits[token] - np.logaddexp.reduce(logits)
                history.append(token)
            return total

        pc, pr = (hand_score(self.model, answer) for answer in self.pair[1:])
        rc, rr = (hand_score(self.reference, answer) for answer in self.pair[1:])
        actual = dpo_loss(self.model, self.reference, prompt, self.chosen, self.rejected)
        self.assertAlmostEqual(actual, np.logaddexp(0, -0.1 * ((pc - rc) - (pr - rr))))

    def test_position_before_first_target_is_the_only_prompt_row_with_direct_gradient(self):
        model = self.model
        backward = model.backward
        seen = []

        def record(gradient):
            seen.append(gradient.copy())
            backward(gradient)

        model.backward = record
        # Use a shorter prompt so a single pass includes earlier prompt rows.
        dpo_step(model, self.reference, self.optimizer, ids(1, 2), ids(4, 0), ids(5, 0))
        self.assertEqual(len(seen), 2)
        for gradient in seen:
            np.testing.assert_array_equal(gradient[0], 0)
            self.assertTrue(np.all(np.any(gradient[1:] != 0, axis=-1)))

    def test_long_prompt_and_answer_score_tail_at_limit_128(self):
        model = Mudak(ModelConfig(9, 8, 128, 2, 12, 0))
        model.lm_head.weight.fill(0)
        reference = deepcopy(model)
        model.lm_head.bias[6] += 2
        prompt = ids(*([1] * 130), 2)
        chosen = ids(*([4] * 129), 6, 0)
        rejected = ids(*([4] * 129), 7, 0)
        # Prefix and EOS terms cancel in this context-independent model.
        self.assertAlmostEqual(
            dpo_loss(model, reference, prompt, chosen, rejected),
            np.logaddexp(0, -0.2),
        )

    def test_common_context_limit_and_single_token_input(self):
        self.reference.config.max_seq_len = 1
        self.assertAlmostEqual(dpo_loss(self.model, self.reference, *self.pair), math.log(2))
        self.assertAlmostEqual(
            dpo_loss(self.model, self.reference, ids(2), ids(0), ids(0)), math.log(2)
        )

    def test_large_negative_margin_stays_finite(self):
        self.model.lm_head.bias[7] = 1e5
        loss = dpo_loss(self.model, self.reference, *self.pair)
        self.assertTrue(math.isfinite(loss))
        self.assertGreater(loss, 1000)

    def test_invalid_inputs_and_aliases_fail_before_step(self):
        cases = [
            (self.pair, {"beta": 0}, ValueError),
            (self.pair, {"max_grad_norm": np.inf}, ValueError),
            ((ids(), *self.pair[1:]), {}, ValueError),
            ((self.prompt[:, None], *self.pair[1:]), {}, ValueError),
            ((self.prompt.astype(np.int32), *self.pair[1:]), {}, TypeError),
            ((self.prompt, ids(-1, 0), self.rejected), {}, ValueError),
            ((self.prompt, ids(9, 0), self.rejected), {}, ValueError),
            ((self.prompt, ids(4, 8), self.rejected), {}, ValueError),
        ]
        for pair, kwargs, error in cases:
            with self.subTest(pair=pair, kwargs=kwargs), self.assertRaises(error):
                dpo_step(self.model, self.reference, self.optimizer, *pair, **kwargs)
        with self.assertRaisesRegex(ValueError, "separate"):
            dpo_loss(self.model, self.model, *self.pair)
        wrong_optimizer = AdamW(self.reference.parameters())
        with self.assertRaisesRegex(ValueError, "Optimizer"):
            dpo_step(self.model, self.reference, wrong_optimizer, *self.pair)
        self.reference.lm_head.bias = self.model.lm_head.bias.view()
        with self.assertRaisesRegex(ValueError, "share"):
            dpo_step(self.model, self.reference, self.optimizer, *self.pair)
        self.assertEqual(self.optimizer.t, 0)
        self.assertEqual(wrong_optimizer.t, 0)
