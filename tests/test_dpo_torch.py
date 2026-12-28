import math
import unittest
from types import SimpleNamespace
from weakref import WeakSet

import numpy as np

from mudakgpt.posttraining.dpo import dpo_loss, dpo_step

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency")
class TorchDPOTest(unittest.TestCase):
    def test_autograd_update_matches_analytic_gradient_and_freezes_reference(self):
        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(vocab_size=6, max_seq_len=2)
                self.table = torch.nn.Parameter(torch.zeros(6, 6))
                self.grad_modes = []

            def forward(self, tokens):
                self.grad_modes.append(torch.is_grad_enabled())
                return self.table[tokens]

        devices = ["cpu"]
        if torch.backends.mps.is_available():
            devices.append("mps")
        if torch.cuda.is_available():
            devices.append("cuda")

        def tokens(*values):
            return np.array(values, dtype=np.int64)

        pair = (tokens(1, 2), tokens(3, 4, 0), tokens(5, 0))
        for device in devices:
            with self.subTest(device=device):
                policy, reference = (Decoder().to(device) for _ in range(2))
                optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01, weight_decay=0)
                self.assertAlmostEqual(dpo_loss(policy, reference, *pair), math.log(2), places=6)
                self.assertEqual(policy.grad_modes, [False] * 5)
                value = dpo_step(policy, reference, optimizer, *pair, beta=0.2)
                self.assertAlmostEqual(value, math.log(2), places=6)
                expected = np.zeros((6, 6), dtype=np.float32)
                for history, target, factor in ((2, 3, -0.1), (3, 4, -0.1), (4, 0, -0.1),
                                                (2, 5, 0.1), (5, 0, 0.1)):
                    expected[history] -= factor / 6
                    expected[history, target] += factor
                np.testing.assert_allclose(policy.table.grad.cpu().numpy(), expected, atol=1e-7)
                self.assertLess(dpo_loss(policy, reference, *pair, beta=0.2), value)
                self.assertFalse(any(reference.grad_modes))
                self.assertIsNone(reference.table.grad)
                self.assertEqual(reference.table.count_nonzero().item(), 0)
                self.assertEqual(optimizer.state[policy.table]["step"].item(), 1)

                # This decoder depends only on the latest token, so all
                # target rows can be evaluated via one independent graph.
                def pair_margin(table):
                    chosen = table[[2, 3, 4]].log_softmax(-1)[[0, 1, 2], [3, 4, 0]].sum()
                    rejected = table[[2, 5]].log_softmax(-1)[[0, 1], [5, 0]].sum()
                    return chosen - rejected

                oracle_table = policy.table.detach().clone().requires_grad_()
                margin = 0.2 * (pair_margin(oracle_table) - pair_margin(reference.table.detach()))
                self.assertGreater(margin.item(), 0)
                oracle = -torch.nn.functional.logsigmoid(margin)
                oracle.backward()
                actual = dpo_step(policy, reference, optimizer, *pair, beta=0.2)
                self.assertAlmostEqual(actual, oracle.item(), places=6)
                torch.testing.assert_close(policy.table.grad, oracle_table.grad)

                dpo_step(policy, reference, optimizer, *pair, max_grad_norm=0.005)
                self.assertAlmostEqual(policy.table.grad.norm().item(), 0.005, places=6)
                reference.table = torch.nn.Parameter(policy.table.detach().view_as(policy.table))
                with self.assertRaisesRegex(ValueError, "share"):
                    dpo_step(policy, reference, optimizer, *pair)

    def test_long_answers_keep_only_one_windows_saved_tensors(self):
        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(vocab_size=6, max_seq_len=128)
                self.table = torch.nn.Parameter(torch.zeros(6, 6))

            def forward(self, tokens):
                return self.table[tokens]

        class Saved:
            def __init__(self, tensor):
                self.tensor = tensor.detach()

        def run(answer_length):
            active = WeakSet()
            peak = 0

            def pack(tensor):
                nonlocal peak
                saved = Saved(tensor)
                active.add(saved)
                peak = max(peak, len(active))
                return saved

            policy, reference = Decoder(), Decoder()
            with torch.no_grad():
                policy.table[3, 4] = 2.0
            optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01, weight_decay=0)
            prompt = np.array([1] * 128 + [2], dtype=np.int64)
            chosen = np.array([3] * (answer_length - 2) + [4, 0], dtype=np.int64)
            rejected = np.array([3] * (answer_length - 2) + [5, 0], dtype=np.int64)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda saved: saved.tensor):
                before = dpo_step(policy, reference, optimizer, prompt, chosen, rejected)
            self.assertAlmostEqual(before, np.logaddexp(0, -0.2), places=5)
            self.assertLess(dpo_loss(policy, reference, prompt, chosen, rejected), before)
            self.assertEqual(optimizer.state[policy.table]["step"].item(), 1)
            self.assertFalse(active)
            return peak

        short_peak = run(3)
        self.assertGreater(short_peak, 0)
        self.assertEqual(run(257), short_peak)
