"""Import Codex feedback for reviewer SFT, prepared chats and labeled preferences."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import unicodedata


_SERVICE = re.compile(
    r"<\s*/?\s*(?:environment_context|instructions|agents(?:\.md)?|user_instructions|"
    r"developer_instructions|system_prompt|hook_prompt|session_handover|tool_result|tool_call|"
    r"function_call|tool_output|tool_response|reasoning|analysis|orchestration|"
    r"oai-mem-citation|citation_entries|rollout_ids|skill|turn_aborted)\b|"
    r"^\s*From:[ \t]*STRUCTWORKER_|\[Agent mail\.|"
    r"^\s*(?:#\s*AGENTS\.md\b|You are working inside Orca\b|Message Type:\s*(?:MESSAGE|FINAL_ANSWER)|"
    r"(?:Your )?(?:coordinator.s Orca session ID|Orca session ID|task ID):\s*(?:orca_session_id|task_)|"
    r"=== (?:CLI COMMANDS|TASK|SUB-DISPATCH) ===)|"
    r"\borca\s+orchestration\s+(?:send|ask|reply|worker-start|task-update)\b",
    re.IGNORECASE | re.MULTILINE,
)
# Require one complete block at the end, with each wrapper on its own line.
# Any unremoved citation marker is handled by the service filter.
_MEMORY_TAIL = re.compile(
    r"^[ \t]*<oai-mem-citation>[ \t]*\r?\n"
    r"[ \t]*<citation_entries>[ \t]*\r?\n[^<>]*"
    r"^[ \t]*</citation_entries>[ \t]*\r?\n"
    r"[ \t]*<rollout_ids>[ \t]*\r?\n[^<>]*"
    r"^[ \t]*</rollout_ids>[ \t]*\r?\n"
    r"[ \t]*</oai-mem-citation>\s*\Z",
    re.MULTILINE,
)
_SENSITIVE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\b(?:sk-[\w-]{12,}|gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[\w_]{12,}|"
    r"glpat-[\w-]{12,}|xox[baprs]-[\w-]{10,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"AIza[\w-]{30,}|eyJ[\w-]+\.[\w-]+\.[\w-]+)\b|"
    r"\b\d{7,12}:[\w-]{30,}\b|\bbearer\s+[\w./+=-]{8,}|"
    r"""\b(?:[\w-]*(?:api[_ -]?key|token|secret|password|passwd|authorization)|пароль)\b["']?\s*[:=]\s*["']?[^\s"',;]{4,}|"""
    r"://[^/@\s]+:[^/@\s]+@|"
    r"[\w.+%-]+@[\w.-]+\.[a-z]{2,}|"
    r"(?<!\w)@[\w]{3,}|"
    r"(?<!\d)(?:\+?\d[ ().-]*){9,19}(?!\d)|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|"
    r"(?:/Users/|/home/|[A-Z]:[\\/]Users[\\/])[^\s/\\]+|"
    r"\b(?:паспорт|снилс|инн|telegram[_ ]?id|user[_ ]?id)\s*[:=]?\s*\d",
    re.IGNORECASE,
)
_BOUNDARIES = {
    "task_started", "task_start", "task_complete", "task_completed",
    "turn_aborted", "turn_cancelled", "turn_failed", "user_input_requested",
}
_OUTPUT_NAMES = ("train.jsonl", "val.jsonl", "preferences.jsonl")


@dataclass
class ImportStats:
    files: int = 0
    lines: int = 0
    invalid: int = 0
    service: int = 0
    sensitive: int = 0
    duplicates: int = 0
    preference_conflicts: int = 0
    train: int = 0
    val: int = 0
    preferences: int = 0


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _unsafe(text):
    if _SERVICE.search(text):
        return "service"
    # Join compatibility characters and remove format controls used as separators.
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    if _SERVICE.search(normalized):
        return "service"
    if _SENSITIVE.search(normalized):
        return "sensitive"
    return None


def _texts_allowed(texts, stats):
    for value in texts:
        reason = _unsafe(value)
        if reason:
            setattr(stats, reason, getattr(stats, reason) + 1)
            return False
    return True


def _files(source, output):
    if source.is_symlink() or not (source.is_file() or source.is_dir()):
        raise ValueError("input must be a regular file or directory")
    source = source.resolve()
    if source == output or (source.is_file() and source.parent == output
                            and source.name in _OUTPUT_NAMES):
        raise ValueError("input and output overlap")
    if source.is_file():
        return [source]
    files = []
    for root, dirs, names in os.walk(source, onerror=_raise_walk_error):
        root = Path(root)
        dirs[:] = sorted(
            name for name in dirs
            if not name.startswith(".") and not (root / name).is_symlink()
            and root / name != output
        )
        files.extend(
            root / name for name in sorted(names)
            if not name.startswith(".") and name.endswith(".jsonl")
            and not (root / name).is_symlink() and (root / name).is_file()
            and name not in _OUTPUT_NAMES
        )
    return files


def _raise_walk_error(error):
    raise error


def _records(path, stats):
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            stats.lines += 1
            try:
                record = json.loads(line.decode("utf-8"))
            except (UnicodeError, ValueError, RecursionError):
                record = None
            if not isinstance(record, dict):
                stats.invalid += 1
                yield {}
            else:
                yield record


def _text(payload, kind):
    content = payload.get("content")
    if not isinstance(content, list) or not content:
        return None
    if not all(isinstance(part, dict) and part.get("type") == kind
               and isinstance(part.get("text"), str) for part in content):
        return None
    return "\n".join(part["text"] for part in content).strip()


def _rollout_events(records):
    # Choose one stream for the entire rollout. A partial response stream is
    # kept conservative instead of borrowing turns from a different stream.
    use_response = any(
        record.get("type") == "response_item" and payload.get("type") == "message"
        and payload.get("role") in ("user", "assistant")
        for record, payload in records
    )
    for record, payload in records:
        kind = record.get("type")
        subtype = payload.get("type")
        turn = payload.get("turn_id") or record.get("turn_id")
        if not record or kind in ("session_meta", "compacted"):
            yield "reset", None, turn
        elif kind == "turn_context":
            yield "context", None, turn
        elif kind == "event_msg" and subtype in _BOUNDARIES:
            if subtype in ("task_complete", "task_completed"):
                yield "complete", _nonempty(payload.get("last_agent_message")), turn
            elif subtype in ("task_start", "task_started"):
                yield "start", None, turn
            else:
                yield "reset", None, turn
        elif kind == "response_item" and use_response and subtype == "message":
            role = payload.get("role")
            if role == "user":
                yield "user", _nonempty(_text(payload, "input_text")), turn
            elif role == "assistant" and payload.get("phase") == "final_answer":
                yield "final", _nonempty(_text(payload, "output_text")), turn
        elif kind == "event_msg" and not use_response:
            if subtype == "user_message":
                attached = payload.get("images") or payload.get("local_images")
                text = None if attached else payload.get("message")
                yield "user", _nonempty(text), turn
            elif subtype == "agent_message":
                phase = payload.get("phase")
                if phase == "final_answer":
                    yield "final", _nonempty(payload.get("message")), turn
                elif phase is None:
                    yield "legacy", _nonempty(payload.get("message")), turn


def _rollout(records):
    """Match task → Codex final → next human message within one session."""
    task = legacy = turn_id = None
    review = None
    awaiting_user = False
    for kind, text, turn in _rollout_events(records):
        mismatch = turn and turn_id and turn != turn_id
        if kind in ("start", "context"):
            # A final can cross one normal turn boundary, never an empty turn.
            if awaiting_user and (kind == "start" or mismatch):
                review = None
            task = legacy = None
            turn_id = turn or (turn_id if awaiting_user else None)
            awaiting_user = True
            continue
        if kind == "reset" or (kind != "user" and mismatch):
            task = legacy = turn_id = review = None
            awaiting_user = False
            continue
        if kind == "user":
            if review and text and not (awaiting_user and mismatch):
                yield (*review, text)
            # Feedback can itself be the task leading to the next Codex reply.
            task = text
            turn_id = turn or (turn_id if awaiting_user else None)
            review = legacy = None
            awaiting_user = False
        elif kind == "legacy":
            legacy = text
        elif kind == "final":
            review = (task, text) if task and text else None
            task = legacy = None
        elif kind == "complete":
            if awaiting_user:
                review = None
            elif task and legacy and text and text.strip() == legacy.strip():
                review = task, legacy
            task = legacy = turn_id = None
            awaiting_user = False


def _nonempty(value):
    if isinstance(value, str) and value.strip() and not re.search(r"[\ud800-\udfff]", value):
        return value
    return None


def _session(value, fallback):
    return ("session", value) if _nonempty(value) else fallback


def _codex_answer(content):
    tail = _MEMORY_TAIL.search(content)
    return content[:tail.start()].rstrip() if tail else content


def _append_chat(messages, session, chats, stats):
    if not isinstance(messages, list) or not messages or len(messages) % 2:
        stats.invalid += 1
        return
    clean = []
    for index, message in enumerate(messages):
        role = ("user", "assistant")[index % 2]
        if (not isinstance(message, dict) or message.get("role") != role
                or not _nonempty(message.get("content"))
                or message.get("phase") not in (None, "final_answer")):
            stats.invalid += 1
            return
        content = message["content"]
        if role == "assistant":
            content = _codex_answer(content)
            if not content:
                stats.service += 1
                return
        clean.append({"role": role, "content": content})
    if _texts_allowed((message["content"] for message in clean), stats):
        chats.append((session, clean))


def _read_file(path, index, chats, preferences, stats):
    fallback = ("file", index)
    session = fallback
    rollout = []
    for record in _records(path, stats):
        if "messages" in record:
            _append_chat(record["messages"], _session(record.get("session_id"), fallback),
                         chats, stats)
            rollout.append(({}, {}))
        elif any(key in record for key in ("prompt", "chosen", "rejected")):
            values = tuple(record.get(key) for key in ("prompt", "chosen", "rejected"))
            if not all(map(_nonempty, values)) or _normalized(values[1]) == _normalized(values[2]):
                stats.invalid += 1
            elif _texts_allowed(values, stats):
                preferences.append(values)
            rollout.append(({}, {}))
        else:
            payload = record.get("payload")
            if record.get("type") == "session_meta" and isinstance(payload, dict):
                # Multiple metadata records in a file can mark different sessions.
                _append_rollout(rollout, session, chats, stats)
                rollout = []
                session = _session(payload.get("id"), fallback)
            elif isinstance(payload, dict):
                rollout.append((record, payload))
            else:
                stats.invalid += int(bool(record))
                rollout.append(({}, {}))
    _append_rollout(rollout, session, chats, stats)


def _append_rollout(records, session, chats, stats):
    for task, answer, feedback in _rollout(records):
        answer = _codex_answer(answer)
        if not answer:
            stats.service += 1
            continue
        if _texts_allowed((task, answer, feedback), stats):
            chats.append((session, [
                {"role": "user", "content": f"Задача:\n{task}\n\nОтвет Codex:\n{answer}"},
                {"role": "assistant", "content": feedback},
            ]))


def _split(chats, val_fraction, stats):
    parents = {}
    pair_sessions = {}
    seen = set()
    unique = []

    def root(session):
        while parents[session] != session:
            parents[session] = parents[parents[session]]
            session = parents[session]
        return session

    for session, messages in chats:
        parents.setdefault(session, session)
        key = tuple(_normalized(message["content"]) for message in messages)
        for pair in zip(key[::2], key[1::2]):
            other = pair_sessions.setdefault(pair, session)
            parents[root(session)] = root(other)
        if key in seen:
            stats.duplicates += 1
        else:
            seen.add(key)
            unique.append((session, {"messages": messages}))

    groups = defaultdict(list)
    for session, example in unique:
        groups[root(session)].append(example)
    count = len(groups)
    val_count = min(count - 1, max(1, round(count * val_fraction))) if count > 1 and val_fraction else 0
    train, val = [], []
    for index, group in enumerate(groups.values()):
        (val if index >= count - val_count else train).extend(group)
    return train, val


def _preferences(rows, stats):
    unique = {}
    conflicts = set()
    for values in rows:
        key = tuple(map(_normalized, values))
        reversed_key = (key[0], key[2], key[1])
        if key in unique:
            stats.duplicates += 1
        if reversed_key in unique:
            conflicts.update((key, reversed_key))
        unique.setdefault(key, dict(zip(("prompt", "chosen", "rejected"), values)))
    stats.preference_conflicts = len(conflicts)
    return [row for key, row in unique.items() if key not in conflicts]


def _write(output, datasets):
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    created = []
    try:
        # Reserve every path before writing data. O_EXCL also rejects symlinks.
        with ExitStack() as stack:
            streams = {}
            for name in datasets:
                path = output / name
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                created.append(path)
                streams[name] = stack.enter_context(os.fdopen(fd, "w", encoding="utf-8", newline="\n"))
            for name, rows in datasets.items():
                for row in rows:
                    streams[name].write(json.dumps(row, ensure_ascii=False) + "\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def import_codex(
    input_path: str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    val_fraction: float = 0.1,
    dry_run: bool = False,
) -> ImportStats:
    """Import one file or directory. Return counters without including chat text."""
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be at least zero and less than one")
    output = Path(output_dir).resolve()
    stats = ImportStats()
    chats, preferences = [], []
    for path in _files(Path(input_path), output):
        _read_file(path, stats.files, chats, preferences, stats)
        stats.files += 1
    train, val = _split(chats, val_fraction, stats)
    preferences = _preferences(preferences, stats)
    stats.train, stats.val, stats.preferences = len(train), len(val), len(preferences)
    if not dry_run:
        _write(output, dict(zip(_OUTPUT_NAMES, (train, val, preferences))))
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="explicit JSONL file or directory")
    parser.add_argument("--output-dir", required=True, help="destination for new dataset files")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true", help="print counts without writing")
    args = parser.parse_args(argv)
    try:
        stats = import_codex(args.input, args.output_dir, val_fraction=args.val_fraction,
                             dry_run=args.dry_run)
    except FileExistsError:
        parser.exit(2, "Import refused: an output path already exists.\n")
    except ValueError:
        parser.exit(2, "Import refused: invalid input, output or validation fraction.\n")
    except OSError:
        parser.exit(2, "Import failed: could not read input or write output.\n")
    print(json.dumps(asdict(stats)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
