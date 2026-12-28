"""Local post-training entry point. Help works without the training dependencies."""

import argparse
import importlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile


DEPENDENCIES = {
    "import": ("data.codex_import", 8),
    "sft": ("posttraining.sft", 5),
    "dpo": ("posttraining.dpo", 7),
    "rl": ("posttraining.rl", 6),
    "chat": ("posttraining.chat", 5),
}


def require(module, pr):
    try:
        return importlib.import_module(f"mudakgpt.{module}")
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("mudakgpt."):
            raise ValueError(f"Нет модуля {error.name}. Требуется PR #{pr}.") from None
        raise ValueError(
            f"Нет пакета {error.name}. Установите зависимости проекта (uv sync)."
        ) from None


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("нужно целое число больше нуля")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("нужно конечное число больше нуля")
    return number


def parser():
    root = argparse.ArgumentParser(description="Локальное дообучение mudakGPT")
    stages = root.add_subparsers(dest="stage", required=True)
    importer = stages.add_parser("import", help="локальный импорт JSONL Codex")
    importer.add_argument("--input", type=Path, required=True)
    importer.add_argument("--output-dir", type=Path, required=True)
    importer.add_argument("--val-fraction", type=float, default=0.1)
    importer.add_argument("--dry-run", action="store_true")

    for stage, help_text in (
        ("sft", "обучение на диалогах"),
        ("dpo", "обучение на парах предпочтений"),
        ("rl", "обучение с проверяемой наградой"),
        ("chat", "генерация одного ответа"),
    ):
        command = stages.add_parser(stage, help=help_text)
        command.add_argument("--device", choices=("auto", "cpu", "cuda", "metal"), default="auto")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--weights", type=Path, required=stage != "sft")
        command.add_argument("--tokenizer", type=Path, required=stage != "sft")
        if stage in ("rl", "chat"):
            command.add_argument("--max-new-tokens", type=positive_int, default=32)
        if stage == "chat":
            command.add_argument("--prompt-file", type=Path, required=True)
            continue
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--epochs", type=positive_int, default=1)
        command.add_argument("--lr", type=positive_float, default=3e-4)
        command.add_argument("--limit", type=positive_int, help="первые N строк каждого набора")
        if stage == "sft":
            command.add_argument("--val-data", type=Path)
            command.add_argument("--batch-size", type=positive_int, default=4)
            command.add_argument("--max-seq-len", type=positive_int, default=64,
                                 help="контекст новой модели без --weights")
            command.add_argument("--num-merges", type=int, default=128,
                                 help="число BPE-слияний нового токенизатора")
        elif stage == "dpo":
            command.add_argument("--beta", type=positive_float, default=0.1)
        else:
            command.add_argument("--samples", type=positive_int, default=4)
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    try:
        if args.stage == "import":
            importer = require(*DEPENDENCIES["import"])
            if not 0 <= args.val_fraction < 1:
                raise ValueError("--val-fraction должен быть в диапазоне [0, 1).")
            if args.dry_run:
                stats = importer.import_codex(
                    args.input, args.output_dir, val_fraction=args.val_fraction, dry_run=True
                )
            else:
                args.output_dir.mkdir(mode=0o700, parents=True)
                try:
                    stats = importer.import_codex(
                        args.input, args.output_dir, val_fraction=args.val_fraction
                    )
                except BaseException:
                    args.output_dir.rmdir()
                    raise
            print(json.dumps(asdict(stats), allow_nan=False))
        else:
            require("devices", 9)
            stage = require(*DEPENDENCIES[args.stage])
            require("posttraining.chat", 5)
            from .local_run import run

            run(args, stage)
    except FileExistsError:
        root.exit(2, "Ошибка: выходной каталог уже существует. Укажите новый --output-dir.\n")
    except (BadZipFile, UnicodeError, KeyError, TypeError):
        root.exit(2, "Ошибка: неверный формат входных данных, NPZ или tokenizer.json.\n")
    except OSError as error:
        root.exit(2, f"Ошибка чтения или записи ({error.strerror}). Проверьте пути и права.\n")
    except (ValueError, RuntimeError, FloatingPointError) as error:
        root.exit(2, f"Ошибка: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
