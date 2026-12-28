"""Training orchestration for the local post-training CLI."""

import copy
import json
import math
from itertools import islice
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from ..checkpoints.weights import load_model, save_weights
from ..data.tokenizer import Tokenizer
from ..devices import resolve_device
from ..inference.generation import generate
from ..models.gpt import Mudak, mudak_v1_config
from ..models.gpt.torch_model import TorchMudak
from ..training.adamw import AdamW
from .chat import encode_prompt, encode_response, prepare_chat_model


def records(path, limit):
    with path.open(encoding="utf-8") as stream:
        lines = ((number, raw) for number, raw in enumerate(stream, 1) if raw.strip())
        for number, raw in islice(lines, limit):
            try:
                row = json.loads(raw)
            except ValueError:
                raise ValueError(f"JSONL, строка {number}: неверный JSON.") from None
            if not isinstance(row, dict):
                raise ValueError(f"JSONL, строка {number}: ожидается объект.")
            yield number, row


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def dialogues(path, limit):
    rows = []
    for number, row in records(path, limit):
        messages = row.get("messages")
        if (not isinstance(messages, list) or not messages or len(messages) % 2
                or any(not isinstance(message, dict)
                       or message.get("role") != ("user", "assistant")[index % 2]
                       or not nonempty(message.get("content"))
                       for index, message in enumerate(messages))):
            raise ValueError(f"Строка {number}: messages должен содержать пары user/assistant.")
        session = row.get("session_id")
        if session is not None and not nonempty(session):
            raise ValueError(f"Строка {number}: session_id должен быть непустой строкой.")
        rows.append((session, messages))
    return rows


def check_validation(train, val):
    def sessions(rows):
        return {session for session, _ in rows if session is not None}

    def pairs(rows):
        return {
            tuple(" ".join(text.casefold().split()) for text in (user["content"], assistant["content"]))
            for _, messages in rows
            for user, assistant in zip(messages[::2], messages[1::2])
        }

    if sessions(train) & sessions(val) or pairs(train) & pairs(val):
        raise ValueError("Обучение и валидация содержат общие сессии или пары сообщений.")


def model_and_tokenizer(args, train):
    if args.weights and not args.tokenizer:
        raise ValueError("Для --weights укажите исходный --tokenizer.")
    if args.tokenizer:
        tokenizer = Tokenizer.load(args.tokenizer)
    else:
        text = "\n".join(message["content"] for _, messages in train for message in messages)
        tokenizer = Tokenizer(text, num_merges=args.num_merges)

    if args.weights:
        model = load_model(args.weights, tokenizer.vocab_size)
    else:
        model = Mudak(mudak_v1_config(tokenizer.vocab_size, max_seq_len=args.max_seq_len))

    if args.stage == "sft":
        return prepare_chat_model(model, tokenizer)
    if tokenizer.user_token_id is None or tokenizer.assistant_token_id is None:
        raise ValueError("Нужен чат-чекпойнт с ролевым tokenizer.json. Сначала запустите SFT.")
    encode_prompt(tokenizer, "")  # Validate the persisted role IDs.
    return model, tokenizer


def sft_epoch(model, tokenizer, stage, optimizer, rows, batch_size):
    windows = (
        window
        for _, messages in rows
        for window in stage.iter_sft_examples(tokenizer, messages, model.config.max_seq_len)
    )
    steps = count = targets = 0
    total_loss = 0.0
    while batch := list(islice(windows, batch_size)):
        x, y, mask = map(np.stack, zip(*batch))
        active = int(mask.sum())
        if optimizer is None:
            loss = stage.sft_loss(model, x, y, mask)
        else:
            loss = stage.sft_step(model, optimizer, x, y, mask, max_grad_norm=1.0)
            steps += 1
        if not math.isfinite(loss):
            raise FloatingPointError("Неконечное значение SFT loss.")
        total_loss += loss * active
        targets += active
        count += len(batch)
    return {"loss": total_loss / targets, "windows": count, "targets": targets, "updates": steps}


def pair_data(args, tokenizer, model):
    make_reward = None
    if args.stage == "rl":
        from .reward import make_reward

    rows = []
    trimmed = 0
    for number, row in records(args.data, args.limit):
        if not nonempty(row.get("prompt")):
            raise ValueError(f"Строка {number}: требуется непустой prompt.")
        prompt = encode_prompt(tokenizer, row["prompt"])
        if args.stage == "dpo":
            chosen, rejected = row.get("chosen"), row.get("rejected")
            if not nonempty(chosen) or not nonempty(rejected) or chosen.strip() == rejected.strip():
                raise ValueError(f"Строка {number}: нужны разные непустые chosen и rejected.")
            rows.append((prompt, encode_response(tokenizer, chosen), encode_response(tokenizer, rejected)))
            continue

        try:
            reward = make_reward(row.get("reward"))
        except ValueError as error:
            raise ValueError(f"Строка {number}: {error}") from None
        context = model.config.max_seq_len
        if context < 4:
            raise ValueError("Для RL нужен контекст минимум 4 токена (роли, EOS и ответ).")
        # Preserve USER and the EOS/ASSISTANT tail, and leave room for sampling.
        room = context - min(args.max_new_tokens, context // 2, context - 3)
        if len(prompt) > room:
            prompt = np.concatenate((prompt[:1], prompt[-(room - 1):]))
            trimmed += 1
        rows.append((prompt, reward))
    return rows, trimmed


def pair_epoch(args, stage, model, reference, optimizer, tokenizer, rows):
    loss = reward = 0.0
    updates = samples = 0
    for row in rows:
        if args.stage == "dpo":
            loss += stage.dpo_step(
                model, reference, optimizer, *row, beta=args.beta, max_grad_norm=1.0
            )
            updates += 1
        else:
            metrics = stage.rl_step(
                model, optimizer, tokenizer, *row, max_new_tokens=args.max_new_tokens,
                num_samples=args.samples, max_grad_norm=1.0,
            )
            loss += metrics["loss"]
            reward += metrics["mean_reward"]
            updates += metrics["updated"]
            samples += metrics["num_samples"]
    result = {"loss": loss / len(rows), "steps": len(rows), "updates": updates}
    if args.stage == "rl":
        result.update(mean_reward=reward / len(rows), samples=samples)
    return result


def report(metrics):
    print(json.dumps(metrics, ensure_ascii=False, allow_nan=False))


def train_to(args, model, tokenizer, rows, val, stage, optimizer, reference, device, rng, trimmed):
    destination = args.output_dir
    destination.mkdir(mode=0o700, parents=True)
    try:
        with TemporaryDirectory(dir=destination) as temporary:
            staging = Path(temporary)
            weights = staging / "model.npz"
            best_loss = math.inf
            saved_epoch = updates = 0
            report({"stage": args.stage, "device": device, "examples": len(rows),
                    "validation_examples": len(val), "trimmed_prompts": trimmed})
            for epoch in range(1, args.epochs + 1):
                rng.shuffle(rows)
                if args.stage == "sft":
                    metrics = sft_epoch(model, tokenizer, stage, optimizer, rows, args.batch_size)
                else:
                    metrics = pair_epoch(args, stage, model, reference, optimizer, tokenizer, rows)
                updates += metrics["updates"]
                validation = sft_epoch(model, tokenizer, stage, None, val, args.batch_size) if val else None
                report({"epoch": epoch, **metrics, "validation": validation})
                if validation is None or validation["loss"] < best_loss:
                    save_weights(model, weights)
                    saved_epoch = epoch
                    if validation is not None:
                        best_loss = validation["loss"]
            tokenizer.save(staging / "tokenizer.json")
            weights.rename(destination / weights.name)
            (staging / "tokenizer.json").rename(destination / "tokenizer.json")
    except BaseException:
        for name in ("model.npz", "tokenizer.json"):
            (destination / name).unlink(missing_ok=True)
        destination.rmdir()
        raise
    report({"saved_epoch": saved_epoch, "total_updates": updates})
    if args.stage == "rl" and not updates:
        print("Предупреждение: ни одного обновления RL. Награда не дала обучающего сигнала.")


def run(args, stage):
    if not 0 <= args.seed < 2**32:
        raise ValueError("--seed должен быть в диапазоне [0, 2**32).")
    device = resolve_device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == "mps":
        torch.mps.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train = val = []
    if args.stage == "sft":
        train = dialogues(args.data, args.limit)
        val = dialogues(args.val_data, args.limit) if args.val_data else []
        check_validation(train, val)
        if args.val_data and not val:
            print("Предупреждение: валидационный набор пуст. Будет сохранена последняя эпоха.")
        if not train:
            raise ValueError("Нет примеров для SFT.")

    model, tokenizer = model_and_tokenizer(args, train)
    if device != "cpu":
        model = TorchMudak(model, device)
    if args.stage == "chat":
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError("Файл запроса пуст.")
        ids = encode_prompt(tokenizer, prompt)
        tokens = generate(model, ids, args.max_new_tokens, tokenizer.eos_token_id)
        print(tokenizer.decode(tokens[len(ids):]))
        return

    trimmed = 0
    if args.stage != "sft":
        train, trimmed = pair_data(args, tokenizer, model)
        if not train:
            raise ValueError("Нет примеров для обучения.")

    reference = copy.deepcopy(model) if args.stage == "dpo" else None
    if device == "cpu":
        optimizer = AdamW(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if reference is not None:
            reference.eval().requires_grad_(False)
    train_to(args, model, tokenizer, train, val, stage, optimizer, reference, device, rng, trimmed)
