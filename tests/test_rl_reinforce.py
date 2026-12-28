import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mudakgpt.models.gpt.config import ModelConfig
from mudakgpt.models.gpt.model import Mudak
from mudakgpt.posttraining.reward import make_reward
from mudakgpt.posttraining.rl import rl_step
from mudakgpt.training.adamw import AdamW


class Tokenizer:
    eos_token_id = 0
    user_token_id = 3
    assistant_token_id = 4

    def decode(self, ids):
        return "".join(" AB"[token] for token in ids)


PROMPT = np.array([3, 2, 4], dtype=np.int64)


def policy(logits):
    logits = np.asarray(logits)[:3]
    exps = np.exp(logits - logits.max())
    return exps / exps.sum()


class ReinforceTests(unittest.TestCase):
    def setUp(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(23)
        self.model = Mudak(ModelConfig(5, 8, 5, 2, 12, 1))
        self.model.lm_head.bias[3:] = 100
        self.optimizer = AdamW(self.model.parameters(), lr=0.0001, weight_decay=0)
        self.tokenizer = Tokenizer()

    def assert_sample_probability_moves(self, sign):
        before = policy(self.model.forward(PROMPT)[-1])
        sampled = []

        def reward(answer):
            sampled.append(answer)
            return sign

        np.random.seed(3)
        result = rl_step(self.model, self.optimizer, self.tokenizer, PROMPT,
                         reward, max_new_tokens=1, num_samples=1)
        action = {"": 0, "A": 1, "B": 2}[sampled[0]]
        after = policy(self.model.forward(PROMPT)[-1])
        self.assertGreater(sign * (after[action] - before[action]), 0)
        self.assertAlmostEqual(result["loss"], -sign * np.log(before[action]))
        self.assertEqual(result["mean_reward"], sign)
        self.assertEqual(result["updated"], 1)
        self.assertGreater(result["grad_norm"], 0)

    def test_positive_reward_increases_sample_probability(self):
        self.assert_sample_probability_moves(1)

    def test_negative_reward_decreases_sample_probability(self):
        self.assert_sample_probability_moves(-1)

    def test_baseline_eos_mask_context_and_prompt_gradient(self):
        sampled = iter([0, 1, 2])
        answers = []
        gradients = []
        backward = self.model.backward
        scorer = make_reward({"exact_match": "AB"})

        def sample(ids, *, p):
            np.testing.assert_array_equal(ids, [0, 1, 2])
            self.assertAlmostEqual(p.sum(), 1)
            return next(sampled)

        def reward(answer):
            answers.append(answer)
            return scorer(answer)

        def record(gradient):
            gradients.append(gradient.copy())
            backward(gradient)

        with patch("numpy.random.choice", side_effect=sample), patch.object(
            self.model, "backward", side_effect=record
        ):
            metrics = rl_step(self.model, self.optimizer, self.tokenizer, PROMPT, reward,
                              num_samples=2, max_grad_norm=0.1)
        self.assertEqual(answers, ["", "AB"])
        self.assertEqual(metrics["mean_reward"], 0)
        self.assertEqual(metrics["mean_response_tokens"], 1.5)
        self.assertEqual([len(grad) for grad in gradients], [3, 4])
        for grad in gradients:
            self.assertTrue(np.all(grad[:2] == 0))
            self.assertTrue(np.all(grad[:, 3:] == 0))
        self.assertGreater(gradients[0][2, 0], 0)
        self.assertLess(gradients[1][2, 1], 0)
        self.assertLess(gradients[1][3, 2], 0)
        norm = np.sqrt(sum(np.sum(grad ** 2) for _, grad in self.model.parameters()))
        self.assertLessEqual(norm, 0.1 + 1e-12)

    def test_numpy_equal_rewards_skip_adamw_after_update(self):
        self.optimizer.weight_decay = 0.1
        rl_step(self.model, self.optimizer, self.tokenizer, PROMPT,
                lambda _: 1, max_new_tokens=1, num_samples=1)
        self.assertEqual(self.optimizer.t, 1)
        self.assertTrue(any(np.any(moment) for moment in self.optimizer.m))
        params = self.model.parameters()
        before = [weight.copy() for weight, _ in params]

        metrics = rl_step(self.model, self.optimizer, self.tokenizer, PROMPT,
                          lambda _: 0.7, max_new_tokens=1, num_samples=3)

        self.assertEqual(self.optimizer.t, 1)
        for expected, (weight, gradient) in zip(before, params, strict=True):
            np.testing.assert_array_equal(weight, expected)
            np.testing.assert_array_equal(gradient, 0)
        self.assertEqual(metrics["updated"], 0)
        self.assertEqual(metrics["loss"], 0)
        self.assertEqual(metrics["grad_norm"], 0)
        self.assertAlmostEqual(metrics["mean_reward"], 0.7)
        self.assertEqual(metrics["num_samples"], 3)
        self.assertEqual(metrics["mean_response_tokens"], 1)

    def test_invalid_reward_and_full_context_do_not_step(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            rl_step(self.model, self.optimizer, self.tokenizer, PROMPT, lambda _: np.nan)
        full = np.array([3, 2, 2, 2, 4], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "context"):
            rl_step(self.model, self.optimizer, self.tokenizer, full, lambda _: 1)
        self.assertEqual(self.optimizer.t, 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency")
    def test_torch_autograd_updates_sampled_action(self):
        import torch

        class TinyPolicy(torch.nn.Module):
            config = SimpleNamespace(vocab_size=5, max_seq_len=5)

            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([0., 0., 0., 100., 100.]))

            def forward(self, ids):
                self_test.assertEqual(ids.device, self.logits.device)
                return self.logits.expand(ids.numel(), -1)

        self_test = self
        for device in ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",):
            with self.subTest(device=device), torch.random.fork_rng(devices=[]):
                torch.manual_seed(23)
                model = TinyPolicy().to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0)
                answers = []

                def reward(answer):
                    answers.append(answer)
                    return -1

                metrics = rl_step(model, optimizer, self.tokenizer, PROMPT,
                                  reward, max_new_tokens=1, num_samples=1)
                logits = model.logits.detach().cpu().numpy()
                action = {"": 0, "A": 1, "B": 2}[answers[0]]
                self.assertLess(policy(logits)[action], 1 / 3)
                np.testing.assert_array_equal(logits[3:], [100., 100.])
                self.assertAlmostEqual(metrics["loss"], -np.log(3), places=6)
                self.assertEqual(metrics["updated"], 1)

                optimizer.param_groups[0]["weight_decay"] = 0.1
                state = optimizer.state[model.logits]
                self.assertEqual(state["step"].item(), 1)
                self.assertTrue(state["exp_avg"].any().item())
                before = model.logits.detach().clone()

                skipped = rl_step(model, optimizer, self.tokenizer, PROMPT,
                                  lambda _: 0.7, max_new_tokens=1, num_samples=3)

                self.assertEqual(state["step"].item(), 1)
                torch.testing.assert_close(model.logits, before, rtol=0, atol=0)
                self.assertIsNone(model.logits.grad)
                self.assertEqual(skipped["updated"], 0)
                self.assertEqual(skipped["loss"], 0)
                self.assertEqual(skipped["grad_norm"], 0)
                self.assertAlmostEqual(skipped["mean_reward"], 0.7)
                self.assertEqual(skipped["num_samples"], 3)
