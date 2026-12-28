import math
import unittest
from types import SimpleNamespace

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
                dpo_step(policy, reference, optimizer, *pair, max_grad_norm=0.005)
                self.assertAlmostEqual(policy.table.grad.norm().item(), 0.005, places=6)
                reference.table = torch.nn.Parameter(policy.table.detach().view_as(policy.table))
                with self.assertRaisesRegex(ValueError, "share"):
                    dpo_step(policy, reference, optimizer, *pair)
