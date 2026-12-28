import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.nn import functional as F

from mudakgpt.checkpoints import load_model, load_weights, save_weights
from mudakgpt.data import Dataset, Tokenizer
from mudakgpt.devices import available_devices
from mudakgpt.inference import generate
from mudakgpt.models.gpt import ModelConfig, Mudak, mudak_v1_config
from mudakgpt.models.gpt.torch_model import TorchMudak
from mudakgpt.training import evaluate, setup_training, train, train_step
from mudakgpt.training.loss import cross_entropy, cross_entropy_backward
from mudakgpt.training.torch_training import TorchAdamW

ROOT = Path(__file__).resolve().parents[1]


class TorchTrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        np.random.seed(42)
        self.config = ModelConfig(
            17, 16, 8, 4, 24, 2, num_kv_heads=2, norm_type="rmsnorm",
            ffn_type="swiglu", tie_weights=True,
        )
        self.data = Dataset(np.arange(28) % 17, 8)

    def test_forward_loss_and_gradients_match_manual_backprop(self):
        x = np.arange(16).reshape(2, 8) % 7
        y = (x + 1) % 7
        for cfg in (self.config, ModelConfig(17, 16, 8, 4, 24, 2, use_rope=False)):
            with self.subTest(config=cfg):
                ref = Mudak(cfg)
                model = TorchMudak(ref, "cpu")
                expected = ref.forward(x)
                logits = model(x)
                np.testing.assert_allclose(logits.detach().numpy(), expected, atol=4e-6)
                loss = F.cross_entropy(logits.flatten(0, -2), torch.as_tensor(y).flatten())
                self.assertAlmostEqual(loss.item(), cross_entropy(expected, y), places=5)
                ref.backward(cross_entropy_backward(expected, y))
                loss.backward()
                np.testing.assert_allclose(
                    model.backbone.token_embedding.weight.grad.numpy(),
                    ref.backbone.token_embedding.grad_weight, rtol=1e-4, atol=1e-5,
                )
                attention = model.backbone.blocks[0].attention
                gradients = attention.qkv.weight.grad.split(attention.head_dim, dim=-1)
                reference = {n: g for n, _, g in ref.backbone.blocks[0].attention.named_parameters()}
                for name, grad in zip(attention.projection_names, gradients, strict=True):
                    np.testing.assert_allclose(grad.numpy(), reference[name + ".weight"], atol=3e-6)
                self.assertEqual(sum(p.numel() for p in model.parameters()),
                                 sum(w.size for w, _ in ref.parameters()))

    def test_offset_and_prebatched_inputs_from_numpy(self):
        source = Mudak(self.config)
        model = TorchMudak(source, "cpu")
        x = np.arange(12).reshape(2, 6)
        y = x + 1
        np.testing.assert_allclose(model(x, offset=2).detach().numpy(),
                                   source.forward(x, offset=2), atol=3e-6)
        with self.assertRaises(ValueError):
            model(x, offset=3)
        expected = cross_entropy(source.forward(x), y)
        losses = train(model, [(x, y)], TorchAdamW(model.parameters()), epochs=1)
        self.assertAlmostEqual(losses[0], expected, places=5)

    def test_unequal_microbatches_clipping_schedule_and_validation(self):
        source = Mudak(self.config)
        model = TorchMudak(source, "cpu")
        reference = TorchMudak(source, "cpu")
        schedule = Mock(side_effect=lambda step: 0.001 / step)
        optimizer = TorchAdamW(model.parameters(), lr=schedule)
        history = []
        # Twenty windows: [3, 3, 3, 3] then [3, 3, 2]. Two optimizer steps per epoch.
        actual = train(model, self.data, optimizer, 2, batch_size=3, accumulation_steps=4,
                       max_grad_norm=0.1, val_dataset=self.data, val_history=history)
        other = TorchAdamW(reference.parameters(), lr=lambda step: 0.001 / step)
        expected = train(reference, self.data, other, 2, batch_size=12, max_grad_norm=0.1)
        np.testing.assert_allclose(actual, expected, atol=2e-6)
        self.assertEqual([call.args[0] for call in schedule.call_args_list], [1, 2, 3, 4])
        self.assertEqual(optimizer.t, 4)
        self.assertEqual(optimizer.lr, 0.00025)
        grads = torch.cat([p.grad.flatten() for p in model.parameters()])
        self.assertAlmostEqual(grads.norm().item(), 0.1, places=5)
        self.assertEqual(len(history), 2)
        self.assertAlmostEqual(history[-1], evaluate(model, self.data, 7), places=5)
        self.assertTrue(model.training)
        self.assertEqual(optimizer.t, 4)
        self.assertTrue(torch.equal(grads, torch.cat([p.grad.flatten() for p in model.parameters()])))

    def test_checkpoint_roundtrip_and_legacy_order(self):
        tokenizer = Tokenizer.load(ROOT / "tokenizer.json")
        legacy = load_model(ROOT / "mudakV1.npz", tokenizer.vocab_size)
        model = TorchMudak(Mudak(legacy.config), "cpu")
        load_weights(model, ROOT / "mudakV1.npz")
        x = tokenizer.encode("Привет")
        np.testing.assert_allclose(model(torch.as_tensor(x)).detach().numpy(), legacy.forward(x), atol=2e-5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            for config in (self.config, legacy.config):
                source = Mudak(config)
                model = TorchMudak(source, "cpu")
                train_step(model, *self.data[0], TorchAdamW(model.parameters()))
                save_weights(model, path)
                restored = load_model(path, config.vocab_size)
                self.assertEqual(restored.config, config)
                weights = model.checkpoint_tensors()
                self.assertEqual(list(weights), [n for n, _, _ in restored.named_parameters()])
                for name, value, _ in restored.named_parameters():
                    np.testing.assert_array_equal(value, weights[name].numpy())
                other = TorchMudak(Mudak(config), "cpu")
                load_weights(other, path)
                for p, q in zip(model.parameters(), other.parameters(), strict=True):
                    self.assertTrue(torch.equal(p, q))

    def test_invalid_checkpoint_leaves_existing_parameters_untouched(self):
        model = TorchMudak(Mudak(self.config), "cpu")
        before = [p.detach().clone() for p in model.parameters()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npz"
            save_weights(Mudak(self.config), path)
            with np.load(path) as archive:
                entries = dict(archive)
            entries["lm_head.bias"][0] = np.nan
            np.savez(path, **entries)
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint tensor"):
                load_weights(model, path)
            for actual, original in zip(model.parameters(), before, strict=True):
                self.assertTrue(torch.equal(actual, original))

    def test_cache_eos_and_sliding_window(self):
        for config in (self.config, ModelConfig(17, 16, 8, 4, 24, 2, use_rope=False)):
            model = TorchMudak(Mudak(config), "cpu")
            tokens = np.arange(10)
            with torch.inference_mode():
                cache = model.new_cache()
                for end in range(3, 9):
                    offset = 0 if end == 3 else end - 1
                    logits = model(torch.as_tensor(tokens[offset:end]), offset, cache=cache)
                    expected = model(torch.as_tensor(tokens[:end]))
                    torch.testing.assert_close(logits[-1], expected[-1], atol=4e-6, rtol=1e-5)
            for size in (3, 8, 10):
                torch.manual_seed(11)
                expected = generate(model, tokens[:size], 9, -1, use_cache=False)
                torch.manual_seed(11)
                np.testing.assert_array_equal(generate(model, tokens[:size], 9, -1), expected)
            with patch("torch.multinomial", return_value=torch.tensor([0])):
                np.testing.assert_array_equal(generate(model, tokens[:2], 3, 0), tokens[:2])

    def test_real_training_on_each_available_accelerator(self):
        accelerators = [name for name in available_devices() if name != "cpu"]
        if not accelerators:
            self.skipTest("CUDA and MPS unavailable")
        for device in accelerators:
            with self.subTest(device=device), tempfile.TemporaryDirectory() as tmp:
                cfg = mudak_v1_config(17, max_seq_len=128, norm_type="rmsnorm", ffn_type="swiglu")
                model, optimizer = setup_training(cfg, device=device)
                data = Dataset(np.arange(145) % 17, 128)
                before = model.backbone.token_embedding.weight.detach().clone()
                valid = []
                losses = train(model, data, optimizer, 1, batch_size=8, accumulation_steps=2,
                               shuffle=True, max_grad_norm=3.0, val_dataset=data, val_history=valid)
                self.assertTrue(np.isfinite(losses + valid).all())
                self.assertEqual(optimizer.t, 2)
                self.assertFalse(torch.equal(before, model.backbone.token_embedding.weight))
                for p in model.parameters():
                    self.assertEqual(p.device.type, device)
                    self.assertEqual(p.grad.device.type, device)
                    self.assertEqual(optimizer.state[p]["exp_avg"].device.type, device)
                    self.assertEqual(optimizer.state[p]["exp_avg_sq"].device.type, device)
                path = Path(tmp) / "weights.npz"
                save_weights(model, path)
                restored = load_model(path, 17, device=device)
                x = data.tokens[:128]
                with torch.inference_mode():
                    logits = restored(torch.as_tensor(x, device=model.device))
                np.testing.assert_allclose(logits.cpu().numpy(), load_model(path, 17).forward(x),
                                           rtol=2e-4, atol=3e-5)
                result = generate(restored, x[:126], 4, -1)
                self.assertEqual(len(result), 130)
