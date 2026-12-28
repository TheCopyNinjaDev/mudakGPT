import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
HAS_DEPS = (
    (REPO / "mudakgpt/devices.py").is_file()
    and (REPO / "mudakgpt/posttraining/reward.py").is_file()
    and (REPO / "mudakgpt/posttraining/dpo.py").is_file()
    and (REPO / "mudakgpt/posttraining/sft.py").is_file()
    and (REPO / "mudakgpt/data/codex_import.py").is_file()
    and importlib.util.find_spec("torch") is not None
)


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "mudakgpt.posttraining", *map(str, args)],
        cwd=REPO, capture_output=True, text=True, timeout=90,
    )


def write_rows(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def dialogue(session, prompt, answer):
    return {"session_id": session, "messages": [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer},
    ]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StandaloneCLI(unittest.TestCase):
    def test_help_without_importing_training_stack(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "mudakgpt.posttraining", "--help"],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for stage in ("import", "sft", "dpo", "rl", "chat"):
            self.assertIn(stage, result.stdout)
            self.assertEqual(cli(stage, "--help").returncode, 0)

    def test_bad_flags_fail_before_loading_dependencies(self):
        result = cli("sft", "--data", "missing", "--output-dir", "unused", "--epochs", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--epochs", result.stderr)

    @unittest.skipIf((REPO / "mudakgpt/devices.py").is_file(), "PR #9 already applied")
    def test_missing_accelerator_pr(self):
        result = cli("sft", "--data", "missing", "--output-dir", "unused")
        self.assertEqual(result.returncode, 2)
        self.assertIn("PR #9", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    @unittest.skipIf((REPO / "mudakgpt/data/codex_import.py").is_file(), "PR #8 already applied")
    def test_missing_import_pr(self):
        result = cli("import", "--input", "missing", "--output-dir", "unused")
        self.assertEqual(result.returncode, 2)
        self.assertIn("PR #8", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


@unittest.skipUnless(HAS_DEPS, "requires assembled PRs #5–#9 and torch")
class IntegratedCLI(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.device = os.environ.get("MUDAK_POSTTRAIN_TEST_DEVICE", "cpu")

    def run_stage(self, *args):
        result = cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def base_model(self):
        from mudakgpt.checkpoints.weights import save_weights
        from mudakgpt.data.tokenizer import Tokenizer
        from mudakgpt.models.gpt import ModelConfig, Mudak

        tokenizer = Tokenizer("toy toy toy", num_merges=3)
        tok = self.root / "base.json"
        tokenizer.save(tok)
        weights = self.root / "base.npz"
        config = ModelConfig(tokenizer.vocab_size, 8, 12, 2, 12, 1, tie_weights=True)
        save_weights(Mudak(config), weights)
        return weights, tok, tokenizer.vocab_size

    def test_import_sft_dpo_rl_and_chat(self):
        from mudakgpt.checkpoints.weights import load_model
        from mudakgpt.data.tokenizer import Tokenizer

        source = self.root / "source"
        source.mkdir()
        write_rows(
            source / "toy.jsonl",
            dialogue("a", "A" * 24, "B" * 26), dialogue("b", "C?", "D"),
            {"prompt": "Q" * 16, "chosen": "R" * 15, "rejected": "S" * 15},
        )
        dataset = self.root / "dataset"
        flags = ("import", "--input", source, "--output-dir", dataset)
        stats = json.loads(self.run_stage(*flags, "--dry-run"))
        self.assertFalse(dataset.exists())
        self.assertEqual((stats["train"], stats["val"], stats["preferences"]), (1, 1, 1))
        self.run_stage(*flags)
        self.assertEqual(cli(*flags).returncode, 2)

        weights, tok, vocab = self.base_model()
        base_hashes = (digest(weights), digest(tok))
        sft = self.root / "sft"
        options = ("--device", self.device, "--seed", 7)
        sft_flags = ("sft", "--weights", weights, "--tokenizer", tok,
                     "--data", dataset / "train.jsonl", "--val-data", dataset / "val.jsonl",
                     "--output-dir", sft, "--batch-size", 2, "--epochs", 2, "--limit", 1, *options)
        output = [json.loads(line) for line in self.run_stage(*sft_flags).splitlines()]
        expected_best = min(output[1:-1], key=lambda row: row["validation"]["loss"])
        self.assertEqual(output[-1]["saved_epoch"], expected_best["epoch"])
        self.assertGreater(output[1]["windows"], 1)
        self.assertEqual(output[1]["targets"], 27)
        self.assertGreater(output[-1]["total_updates"], 0)
        self.assertEqual(cli(*sft_flags).returncode, 2)
        self.assertEqual((digest(weights), digest(tok)), base_hashes)

        sft_tok = Tokenizer.load(sft / "tokenizer.json")
        self.assertEqual(sft_tok.vocab_size, vocab + 2)
        self.assertIsNotNone(sft_tok.assistant_token_id)
        load_model(sft / "model.npz", sft_tok.vocab_size)
        checkpoint = ("--weights", sft / "model.npz", "--tokenizer", sft / "tokenizer.json")
        sft_hashes = tuple(digest(sft / name) for name in ("model.npz", "tokenizer.json"))

        dpo = self.root / "dpo"
        output = self.run_stage("dpo", *checkpoint, "--data", dataset / "preferences.jsonl",
                                "--output-dir", dpo, *options)
        self.assertEqual(json.loads(output.splitlines()[-1])["total_updates"], 1)
        self.assertEqual(digest(dpo / "tokenizer.json"), sft_hashes[1])

        rl_data = self.root / "reward.jsonl"
        write_rows(rl_data, {"prompt": "T" * 30, "reward": {"min_chars": 0}})
        rl = self.root / "rl"
        output = self.run_stage("rl", *checkpoint, "--data", rl_data, "--output-dir", rl,
                                "--max-new-tokens", 3, "--samples", 2, *options)
        self.assertEqual(json.loads(output.splitlines()[0])["trimmed_prompts"], 1)
        self.assertEqual(json.loads(output.splitlines()[-2])["total_updates"], 0)
        self.assertIn("ни одного обновления", output)
        self.assertEqual(digest(rl / "model.npz"), sft_hashes[0])

        rl_updated = self.root / "rl-updated"
        output = self.run_stage("rl", *checkpoint, "--data", rl_data,
                                "--output-dir", rl_updated, "--max-new-tokens", 3,
                                "--samples", 1, *options)
        self.assertEqual(json.loads(output.splitlines()[-1])["total_updates"], 1)
        self.assertNotEqual(digest(rl_updated / "model.npz"), sft_hashes[0])
        self.assertEqual(tuple(digest(sft / name) for name in ("model.npz", "tokenizer.json")), sft_hashes)

        prompt = self.root / "prompt.txt"
        prompt.write_text("Question " * 20, encoding="utf-8")
        for directory in (sft, dpo, rl_updated):
            self.run_stage("chat", "--weights", directory / "model.npz", "--tokenizer",
                           directory / "tokenizer.json", "--prompt-file", prompt,
                           "--max-new-tokens", 2, *options)

    def test_fresh_sft_resume_and_eos(self):
        from mudakgpt.checkpoints.weights import load_model, save_weights
        from mudakgpt.data.tokenizer import Tokenizer

        data, fresh, resumed = (self.root / name for name in ("train", "fresh", "resumed"))
        write_rows(data, dialogue("x", "Hi", "OK"))
        flags = ("sft", "--data", data, "--device", self.device)
        self.run_stage(*flags, "--output-dir", fresh, "--num-merges", 0, "--max-seq-len", 8)
        self.run_stage(*flags, "--output-dir", resumed, "--weights", fresh / "model.npz",
                       "--tokenizer", fresh / "tokenizer.json")
        tokenizer = Tokenizer.load(resumed / "tokenizer.json")
        self.assertEqual(tokenizer.vocab_size, 259)
        self.assertEqual(digest(fresh / "tokenizer.json"), digest(resumed / "tokenizer.json"))

        model = load_model(resumed / "model.npz", tokenizer.vocab_size)
        model.lm_head.bias[tokenizer.eos_token_id] = 1000
        eos_weights = self.root / "eos.npz"
        save_weights(model, eos_weights)
        prompt = self.root / "prompt.txt"
        prompt.write_text("Hi", encoding="utf-8")
        answer = self.run_stage("chat", "--weights", eos_weights, "--tokenizer",
                                resumed / "tokenizer.json", "--prompt-file", prompt,
                                "--max-new-tokens", 12, "--device", self.device)
        self.assertEqual(answer, "\n")

    def test_validation_overlap_and_malformed_rows(self):
        train, val, dest = (self.root / name for name in ("train", "val", "output"))
        write_rows(train, dialogue("same", "Toy", "A"))
        write_rows(val, dialogue("same", "Other", "B"))
        flags = ("sft", "--data", train, "--val-data", val, "--output-dir", dest, "--device", self.device)
        result = cli(*flags)
        self.assertEqual(result.returncode, 2)
        self.assertIn("общие сессии", result.stderr)
        self.assertFalse(dest.exists())

        val.write_text('{"hidden": "SYNTHETIC_MARKER"\n', encoding="utf-8")
        result = cli(*flags)
        self.assertEqual(result.returncode, 2)
        self.assertIn("строка 1", result.stderr)
        self.assertNotIn("SYNTHETIC_MARKER", result.stderr)
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
