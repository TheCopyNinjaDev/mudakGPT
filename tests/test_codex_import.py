import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from mudakgpt.data.codex_import import import_codex


def response(role, text, phase=None, **extra):
    return record("response_item", "message", role=role, phase=phase, content=[
        {"type": "input_text" if role == "user" else "output_text", "text": text},
    ], **extra)


def record(kind, subtype, **payload):
    return {"type": kind, "payload": {"type": subtype, **payload}}


def event(subtype, **payload):
    return record("event_msg", subtype, **payload)


def cleaned(*texts, **metadata):
    return {"messages": [
        {"role": ("user", "assistant")[index % 2], "content": value}
        for index, value in enumerate(texts)
    ], **metadata}


def question(text, **extra):
    return response("user", text, **extra)


def final(text, **extra):
    return response("assistant", text, "final_answer", **extra)


class CodexImportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.input = self.root / "selected"
        self.output = self.root / "output"
        self.input.mkdir()

    def write(self, name, *rows):
        path = self.input / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def read(self, name="train"):
        return [json.loads(line) for line in
                (self.output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_rollout_pairs_and_source_priority(self):
        path = self.write(
            "chat.jsonl",
            record("session_meta", "meta", id="учебная-сессия"),
            event("task_started"),
            question("Что такое градиент?"),
            event("user_message", message="Чужой вариант запроса"),
            response("assistant", "Сейчас посмотрю", "commentary"),
            record("response_item", "reasoning", text="Размышление"),
            record("response_item", "function_call", arguments="Аргументы"),
            record("response_item", "function_call_output", output="Вывод"),
            response("developer", "Служебное указание"),
            response("system", "Системное указание"),
            response("assistant", "Ответ без фазы"),
            final("Вектор частных производных."),
            event("agent_message", phase="final_answer", message="Дублирующий ответ"),
            event("task_complete"),
            {"type": "turn_context", "payload": {"turn_id": "новый"}},
            question("А что такое шаг обучения?"),
            final("Множитель при обновлении параметров."),
            final("Этот ответ пришёл без вопроса."),
        )
        stats = import_codex(path, self.output)
        self.assertEqual((stats.train, stats.val, stats.preferences), (2, 0, 0))
        self.assertEqual(self.read(), [
            cleaned("Что такое градиент?", "Вектор частных производных."),
            cleaned("А что такое шаг обучения?", "Множитель при обновлении параметров."),
        ])

    def test_aborted_and_unrelated_turns_do_not_pair(self):
        self.write(
            "chat.jsonl",
            question("Брошенная задача"),
            event("turn_aborted"),
            final("Ответ другой задачи"),
            question("Вопрос со старым ID", turn_id="один"),
            final("Ответ с другим ID", turn_id="два"),
            question("Запрос перед новым контекстом"),
            {"type": "turn_context", "payload": {}},
            final("Ответ после смены контекста"),
            question("Первый запрос"),
            question("Новый запрос"),
            final("Ответ новому запросу"),
            question("Старый запрос перед служебным сообщением"),
            question("<environment_context>среда</environment_context>"),
            final("Ответ после служебного запроса"),
            question("Запрос перед повреждённой строкой"),
        )
        with (self.input / "chat.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("{broken\n")
            stream.write(json.dumps(final("Непривязанный ответ")) + "\n")
        stats = import_codex(self.input, self.output)
        self.assertEqual((stats.invalid, stats.service), (1, 1))
        self.assertEqual(self.read(), [cleaned("Новый запрос", "Ответ новому запросу")])

    def test_event_stream_requires_final_phase_or_completion_confirmation(self):
        self.write(
            "legacy.jsonl",
            event("user_message", message="Реши первый пример"),
            event("agent_message", message="Промежуточное сообщение"),
            event("agent_message", message="Первое решение"),
            event("task_complete", last_agent_message="Первое решение"),
            event("user_message", message="Реши второй пример"),
            event("agent_message", phase="commentary", message="Промежуточное сообщение"),
            event("agent_message", phase="final_answer", message="Второе решение"),
            event("task_complete", last_agent_message="Второе решение"),
            event("user_message", message="Незавершённый запрос"),
            event("agent_message", message="Неясная фаза"),
            event("task_complete", last_agent_message="Другое сообщение"),
            event("user_message", message="Запрос в конце файла"),
            event("agent_message", message="Без подтверждения"),
        )
        import_codex(self.input, self.output)
        self.assertEqual(self.read(), [
            cleaned("Реши первый пример", "Первое решение"),
            cleaned("Реши второй пример", "Второе решение"),
        ])

    def test_recursive_split_binds_sessions_and_duplicate_pairs(self):
        self.write("01.jsonl",
                   cleaned("Общий вопрос", "Общий ответ", session_id="a"),
                   cleaned("Уточнение", "Уточняющий ответ", session_id="a"))
        self.write("nested/02.jsonl",
                   cleaned(" Общий   вопрос ", "Общий ответ", session_id="b"),
                   cleaned("Вопрос B", "Ответ B", "Общий вопрос", "Общий ответ", session_id="b"))
        self.write("nested/03.jsonl", cleaned("Вопрос C", "Ответ C", session_id="c"))
        stats = import_codex(self.input, self.output)
        self.assertEqual((stats.files, stats.duplicates, stats.train, stats.val), (3, 1, 3, 1))
        self.assertEqual(len(self.read()[2]["messages"]), 4)
        self.assertEqual(self.read("val"), [cleaned("Вопрос C", "Ответ C")])

    def test_one_file_without_session_ids_stays_together(self):
        self.write("clean.jsonl", cleaned("Привет", "Здравствуйте"),
                   cleaned("Продолжим?", "Да", "С чего?", "С примера"))
        stats = import_codex(self.input, self.output, val_fraction=0.9)
        self.assertEqual((stats.train, stats.val), (2, 0))
        self.assertEqual(self.read("val"), [])

    def test_rollout_session_id_groups_files(self):
        for index in range(2):
            self.write(f"part-{index}.jsonl", record("session_meta", "meta", id="единая"),
                       question(f"Вопрос {index}"), final(f"Ответ {index}"))
        stats = import_codex(self.input, self.output)
        self.assertEqual((stats.train, stats.val), (2, 0))

    def test_rejects_sensitive_and_service_examples_as_whole_rows(self):
        samples = [
            "test-user@example.invalid",
            "Телефон +7 (000) 000-00-00",
            "ghp_" + "Z" * 36,
            "Authorization: Bearer synthetic-placeholder",
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            "token = synthetic-placeholder",
            "Файл /" + "Users/пример/проект",
            "Telegram @synthetic_example",
            "Адрес 192.0.2.1",
        ]
        services = ["# AGENTS.md instructions", "<hook_prompt>служебное</hook_prompt>",
                    "<analysis>служебное</analysis>", "=== TASK ===\nПоручение"]
        self.write("risk.jsonl", *(
            cleaned("Безопасный вопрос", "Ответ", "Подробности", sample)
            for sample in samples + services
        ), cleaned("Чистый вопрос", "Чистый ответ"))
        stats = import_codex(self.input, self.output)
        self.assertEqual((stats.sensitive, stats.service), (len(samples), len(services)))
        self.assertEqual(self.read(), [cleaned("Чистый вопрос", "Чистый ответ")])

    def test_strips_memory_tail_before_filter_and_deduplication(self):
        tail = (
            "<oai-mem-citation>\n<citation_entries>\n"
            "example@example.invalid:1-2|note=[Учебная ссылка]\n"
            "</citation_entries>\n<rollout_ids>\n"
            "</rollout_ids>\n</oai-mem-citation>"
        )
        self.write("01-rollout.jsonl", question("Первый вопрос"),
                   final("Первый ответ.\n\n" + tail))
        self.write("02-clean.jsonl",
                   cleaned("Первый вопрос", "Первый ответ."),
                   cleaned("Второй вопрос", "Второй ответ.\n" + tail.replace("\n", "\r\n"),
                           "Уточнение", "Уточняющий ответ."))
        stats = import_codex(self.input, self.output, val_fraction=0)
        self.assertEqual((stats.train, stats.duplicates, stats.sensitive), (2, 1, 0))
        self.assertEqual(self.read(), [
            cleaned("Первый вопрос", "Первый ответ."),
            cleaned("Второй вопрос", "Второй ответ.", "Уточнение", "Уточняющий ответ."),
        ])

    def test_rejects_ambiguous_memory_markup_and_worker_messages(self):
        tail = (
            "<oai-mem-citation>\n<citation_entries>\n</citation_entries>\n"
            "<rollout_ids>\n</rollout_ids>\n</oai-mem-citation>"
        )
        suspicious = [
            tail,
            "Ответ.\n" + tail.removesuffix("</oai-mem-citation>"),
            "Ответ.\n" + tail + "\nПродолжение ответа.",
            "Ответ.\n" + tail + "\n" + tail,
            "Ответ. " + tail,
            "Ответ.\n<citation_entries>\n",
            "<skill>Служебное содержимое</skill>",
            "<turn_aborted>",
            "From: STRUCTWORKER_SYNTHETIC\nСообщение",
            "[Agent mail. Учебное сообщение]",
        ]
        for index, value in enumerate(suspicious):
            self.write(f"raw-{index}.jsonl", question("Вопрос"), final(value))
        self.write("clean.jsonl", *(cleaned("Вопрос", value) for value in suspicious),
                   cleaned("Вопрос.\n" + tail, "Ответ."),
                   cleaned("Чистый вопрос", "Чистый ответ"))
        stats = import_codex(self.input, self.output)
        self.assertEqual((stats.train, stats.service), (1, 2 * len(suspicious) + 1))
        self.assertEqual(self.read(), [cleaned("Чистый вопрос", "Чистый ответ")])

    def test_preferences_require_explicit_labels_and_drop_opposites(self):
        first = {"prompt": "Как упростить предложение?", "chosen": "Убрать повтор.",
                 "rejected": "Добавить повтор."}
        second = {"prompt": "Куда идти?", "chosen": "Налево", "rejected": "Направо"}
        self.write("labels.jsonl", first, first, second,
                   dict(second, chosen=second["rejected"], rejected=second["chosen"]),
                   dict(first, chosen="example@example.invalid"),
                   dict(first, rejected=first["chosen"]),
                   cleaned("Как дела?", "Хорошо"))
        stats = import_codex(self.input, self.output)
        self.assertEqual((stats.preferences, stats.duplicates, stats.preference_conflicts,
                          stats.sensitive, stats.invalid), (1, 1, 2, 1, 1))
        self.assertEqual(self.read("preferences"), [first])
        self.assertEqual(self.read(), [cleaned("Как дела?", "Хорошо")])

    def test_scan_skips_hidden_files_symlinks_and_output_dir(self):
        outside = self.root / "outside.jsonl"
        outside.write_text(json.dumps(cleaned("Внешний вопрос", "Внешний ответ")), encoding="utf-8")
        (self.input / "link.jsonl").symlink_to(outside)
        (self.input / "external").symlink_to(self.root, target_is_directory=True)
        self.write(".hidden.jsonl", cleaned("Скрытый вопрос", "Скрытый ответ"))
        self.write("result/other.jsonl", cleaned("Файл в каталоге вывода", "Ответ"))
        self.write("a.jsonl", cleaned("Выбранный вопрос", "Выбранный ответ"))
        stats = import_codex(self.input, self.input / "result")
        self.assertEqual((stats.files, stats.train), (1, 1))
        with self.assertRaises(ValueError):
            import_codex(self.input / "link.jsonl", self.output)

    def test_private_modes_and_no_overwrite(self):
        path = self.write("clean.jsonl", cleaned("Вопрос", "Ответ"))
        import_codex(path, self.output)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o700)
            for path_out in self.output.iterdir():
                self.assertEqual(stat.S_IMODE(path_out.stat().st_mode), 0o600)
        (self.output / "train.jsonl").unlink()
        with self.assertRaises(FileExistsError):
            import_codex(path, self.output)
        self.assertFalse((self.output / "train.jsonl").exists())
        self.assertEqual(self.read("val"), [])

    def test_cli_dry_run_and_write_show_only_counts(self):
        secret_path = self.write("selected-name.jsonl", cleaned("Синтетический вопрос", "Ответ"))
        args = [sys.executable, "-m", "mudakgpt.data.codex_import", "--input", str(secret_path),
                "--output-dir", str(self.output)]
        dry_run = subprocess.run(args + ["--dry-run"], capture_output=True, text=True, check=True)
        self.assertFalse(self.output.exists())
        self.assertEqual(json.loads(dry_run.stdout)["train"], 1)
        result = subprocess.run(args, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout, dry_run.stdout)
        refused = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        for process in (dry_run, result, refused):
            self.assertNotIn("Синтетический", process.stdout + process.stderr)
            self.assertNotIn("selected-name", process.stdout + process.stderr)


if __name__ == "__main__":
    unittest.main()
