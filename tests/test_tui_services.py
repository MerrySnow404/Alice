from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from kokoro.memory.models import MemoryRecordDraft
from kokoro.memory.store import MemoryStore
from kokoro.tui import services
from kokoro.tui.services import (
    CharacterService,
    ConfigService,
    DebugInputChannel,
    DebugRunService,
    LogService,
    MemoryService,
    MemoryUnavailable,
    RuntimeBusyError,
    RuntimeLaunchOptions,
    RuntimeSupervisor,
    ToolCatalogService,
    TuiServices,
    UnsafeConfigError,
    UnsafePathError,
    ensure_within_root,
    sanitize_terminal_text,
    start_runtime,
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_json(path: Path, payload: object) -> Path:
    return _write(path, json.dumps(payload, ensure_ascii=False))


def _jsonl(records: list[dict]) -> str:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"


class _FakeProcess:
    """Small Popen stand-in: no child processes, full call recording."""

    instances: list["_FakeProcess"] = []
    wait_plan: list[bool] = []

    def __init__(self, argv, **kwargs):
        self.argv = list(argv)
        self.kwargs = kwargs
        self.pid = 4242
        self.returncode: int | None = None
        self.terminated = 0
        self.killed = 0
        self.wait_calls = 0
        self.wait_plan = list(type(self).wait_plan)
        type(self).instances.append(self)

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1
        if self.returncode is None:
            self.returncode = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.wait_plan and self.wait_plan.pop(0):
            raise subprocess.TimeoutExpired(self.argv, timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.killed += 1
        self.returncode = -9


def _fake_factory(plan: list[bool] | None = None):
    _FakeProcess.instances = []
    _FakeProcess.wait_plan = list(plan or [])

    def factory(argv, **kwargs):
        return _FakeProcess(argv, **kwargs)

    return factory


class TerminalSanitizationTests(unittest.TestCase):
    def test_osc_csi_and_unterminated_osc_are_removed(self) -> None:
        raw = (
            "plain"
            "\x1b]0;window-title\x07"
            "\x1b]8;;https://evil.example\x1b\\link\x1b]8;;\x1b\\"
            "\x1b[31mred\x1b[0m"
            "\x1b]52;c;c2VjcmV0"
        )
        cleaned = sanitize_terminal_text(raw)
        self.assertNotIn("\x1b", cleaned)
        self.assertIn("plain", cleaned)
        self.assertIn("link", cleaned)
        self.assertIn("red", cleaned)
        self.assertNotIn("window-title", cleaned)
        self.assertNotIn("evil.example", cleaned)
        self.assertNotIn("c2VjcmV0", cleaned)

    def test_c1_control_and_bidi_bytes_are_removed(self) -> None:
        raw = "a\x9d0;title\x9cb\x9b31mc\x08d\x7fe\u202ef"
        self.assertEqual(sanitize_terminal_text(raw), "abcdef")
        self.assertEqual(sanitize_terminal_text("line1\r\nline2\tend"), "line1\nline2\tend")

    def test_redact_text_sanitizes_before_redacting(self) -> None:
        cleaned = services.redact_text("before\x1b]0;evil\x07after api_key=supersecret")
        self.assertNotIn("\x1b", cleaned)
        self.assertNotIn("supersecret", cleaned)
        self.assertEqual(cleaned, "beforeafter api_key=***redacted***")

    def test_character_metadata_is_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_json(
                root / "characters" / "alice" / "alice.json",
                {
                    "name": "Ali\x1b]0;evil\x07ce",
                    "description": "\x1b[31mquiet\x1b[0m",
                },
            )
            summary = CharacterService(root).list()[0]
            self.assertEqual(summary.name, "Alice")
            self.assertEqual(summary.description, "quiet")

    def test_config_snapshot_values_are_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "config" / "00.toml", 'label = "a\\u001b]0;t\\u0007b"\n')
            snapshot = ConfigService(root).snapshot()
            self.assertEqual(snapshot.values["label"], "ab")


class PathSafetyTests(unittest.TestCase):
    def test_relative_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            root.mkdir()
            with self.assertRaises(UnsafePathError):
                ensure_within_root(root, "../outside.txt")
            with self.assertRaises(UnsafePathError):
                ensure_within_root(root, "logs/../../outside.txt")

    def test_absolute_path_outside_root_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "project"
            root.mkdir()
            outside = base / "outside"
            outside.mkdir()
            with self.assertRaises(UnsafePathError):
                ensure_within_root(root, outside / "file.txt")
            inside = ensure_within_root(root, root / "logs" / "a.log")
            self.assertTrue(inside.is_relative_to(root.resolve()))


class ConfigServiceTests(unittest.TestCase):
    def test_snapshot_redacts_secrets_and_ignores_local_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "config" / "00_identity.toml",
                'deepseek_api_key = "sk-abcdefgh12345678"\n'
                'tts_voice_id = "voice-1"\n'
                "max_tokens = 512\n"
                "[qq]\n"
                'token = "qq-token-value"\n',
            )
            _write_json(root / "config.json", {"charglm_api_key": "json-secret"})
            snapshot = ConfigService(root).snapshot()
            self.assertEqual(snapshot.values["deepseek_api_key"], services.REDACTED)
            self.assertEqual(snapshot.values["qq"]["token"], services.REDACTED)
            self.assertEqual(snapshot.values["tts_voice_id"], "voice-1")
            self.assertEqual(snapshot.values["max_tokens"], 512)
            self.assertNotIn("charglm_api_key", snapshot.values)
            self.assertTrue(snapshot.local_json_present)
            self.assertEqual(snapshot.files, ("00_identity.toml",))

    def test_write_overrides_is_atomic_and_merges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = ConfigService(root)
            target = service.write_overrides(
                {"llm_model": "model-a", "max_tokens": 128, "qq": {"enabled": False}}
            )
            self.assertTrue(target.is_file())
            self.assertEqual(
                tomllib.loads(target.read_text(encoding="utf-8")),
                {"llm_model": "model-a", "max_tokens": 128, "qq": {"enabled": False}},
            )

            service.write_overrides({"tts_volume": 0.8})
            merged = tomllib.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(merged["llm_model"], "model-a")
            self.assertEqual(merged["qq"], {"enabled": False})
            self.assertEqual(merged["tts_volume"], 0.8)
            self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_write_overrides_rejects_secrets_and_bad_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = ConfigService(Path(tmp))
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"deepseek_api_key": "sk-abcdefgh"})
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"nested": {"vts_token": "x"}})
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({}, filename="../evil.toml")
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"bad key": 1})
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"empty": None})
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"a": {"b": {"c": {"d": {"e": 1}}}}})

    def test_write_overrides_is_merge_only_and_preserves_existing_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            service = ConfigService(Path(tmp))
            target = service.write_overrides({"llm_model": "model-a", "qq": {"enabled": True}})
            service.write_overrides({"qq": {"port": 8080}})
            merged = tomllib.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(merged["llm_model"], "model-a")
            self.assertEqual(merged["qq"], {"enabled": True, "port": 8080})
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"llm_model": "model-b"}, merge=False)
            self.assertEqual(
                tomllib.loads(target.read_text(encoding="utf-8"))["llm_model"], "model-a"
            )

    def test_write_overrides_refuses_secret_in_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = ConfigService(root)
            target = service.write_overrides({"llm_model": "model-a"})
            original = 'llm_model = "model-a"\nsecret_token = "keep-me"\n'
            target.write_text(original, encoding="utf-8")
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"tts_volume": 0.5})
            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertEqual(list(target.parent.glob(".*.tmp")), [])

    def test_write_overrides_refuses_symlinked_target_and_config_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "project"
            (root / "config").mkdir(parents=True)
            outside = base / "outside.toml"
            outside.write_text('keep = "outside"\n', encoding="utf-8")
            target = root / "config" / "99_tui_overrides.toml"
            try:
                target.symlink_to(outside)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")

            service = ConfigService(root)
            with self.assertRaises(UnsafeConfigError):
                service.write_overrides({"llm_model": "model-a"})
            self.assertEqual(outside.read_text(encoding="utf-8"), 'keep = "outside"\n')
            target.unlink()

            real_config = base / "real_config"
            real_config.mkdir()
            (root / "config").rmdir()
            try:
                (root / "config").symlink_to(real_config, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"directory symlinks unavailable: {exc}")
            with self.assertRaises(UnsafeConfigError):
                ConfigService(root).write_overrides({"llm_model": "model-a"})
            self.assertEqual(list(real_config.iterdir()), [])

    def test_write_overrides_refuses_paths_flagged_as_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config").mkdir()
            service = ConfigService(root)
            target = root / "config" / "99_tui_overrides.toml"

            with mock.patch.object(services, "_is_link_path", side_effect=[True, False]):
                with self.assertRaises(UnsafeConfigError):
                    service.write_overrides({"llm_model": "model-a"})
            with mock.patch.object(services, "_is_link_path", side_effect=[False, True]):
                with self.assertRaises(UnsafeConfigError):
                    service.write_overrides({"llm_model": "model-a"})
            self.assertFalse(target.exists())


class CharacterServiceTests(unittest.TestCase):
    def test_list_returns_short_public_fields_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_json(
                root / "characters" / "alice" / "alice.json",
                {"name": "Alice", "description": "d" * 300, "background": "private"},
            )
            _write_json(root / "characters" / "bob" / "bob.json", {"name": "Bob", "description": ""})
            (root / "characters" / "_backup" / "alice").mkdir(parents=True)
            _write(
                root / "characters" / "alice" / "config.toml",
                'llm_model = "model-a"\ncharglm_api_key = "secret-key"\n',
            )

            summaries = CharacterService(root).list()
            self.assertEqual([item.id for item in summaries], ["alice", "bob"])
            alice = summaries[0]
            self.assertLessEqual(len(alice.description), 120)
            self.assertNotIn("background", alice.as_dict())
            self.assertTrue(alice.has_config)

            config = CharacterService(root).config("alice")
            self.assertEqual(config["llm_model"], "model-a")
            self.assertEqual(config["charglm_api_key"], services.REDACTED)

    def test_invalid_character_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(UnsafePathError):
                CharacterService(Path(tmp)).config("../alice")
            self.assertFalse(CharacterService(Path(tmp)).exists("../alice"))


class MemoryServiceTests(unittest.TestCase):
    def _make_store(self, root: Path) -> MemoryStore:
        store = MemoryStore(character_id="alice", root=root)
        store.write(
            MemoryRecordDraft(
                character_id="alice",
                content="雪吱记录红石农场，收集率 100% 的漏斗顺序。",
                summary="红石农场路线",
                keywords=["红石", "农场"],
                importance=0.7,
            )
        )
        store.write(
            MemoryRecordDraft(
                character_id="alice",
                content="铁傀儡农场的刷新条件。",
                summary="铁傀儡",
                keywords=["铁傀儡"],
            )
        )
        return store

    def test_list_search_get_and_stats_are_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_store(root)
            db_path = root / "characters" / "alice" / "memory" / "store.sqlite"
            before = sorted(path.name for path in db_path.parent.iterdir())

            memory = MemoryService(root)
            listed = memory.list_records("alice", limit=10)
            self.assertEqual(len(listed), 2)
            self.assertTrue(all("content_preview" in item for item in listed))
            self.assertTrue(all("content" not in item for item in listed))

            hits = memory.search("alice", "红石")
            self.assertEqual(len(hits), 1)
            self.assertIn("红石", hits[0]["summary"])

            record = memory.get_record("alice", listed[0]["id"])
            self.assertIn("content", record)
            stats = memory.stats("alice")
            self.assertTrue(stats["available"])
            self.assertEqual(stats["active"], 2)

            after = sorted(path.name for path in db_path.parent.iterdir())
            self.assertEqual(before, after)

    def test_search_escapes_like_wildcards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_store(root)
            # Only the first record contains a literal percent sign.
            hits = MemoryService(root).search("alice", "%")
            self.assertEqual(len(hits), 1)
            self.assertIn("100%", hits[0]["content_preview"])

    def test_search_rejects_queries_without_visible_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_store(root)
            with self.assertRaises(ValueError):
                MemoryService(root).search("alice", "\x1b]0;title\x07")

    def test_long_content_is_clipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = MemoryStore(character_id="alice", root=root)
            record = store.write(
                MemoryRecordDraft(character_id="alice", content="长" * 6000, summary="long")
            )
            memory = MemoryService(root)
            preview = memory.list_records("alice", limit=1)[0]
            self.assertLessEqual(len(preview["content_preview"]), services.MAX_PREVIEW_CHARS)
            self.assertTrue(preview["content_truncated"])
            full = memory.get_record("alice", record.id)
            self.assertLessEqual(len(full["content"]), services.MAX_RECORD_CHARS)
            self.assertTrue(full["content_truncated"])
            self.assertEqual(full["content_chars"], 6000)

    def test_missing_database_is_not_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            memory = MemoryService(root)
            with self.assertRaises(MemoryUnavailable):
                memory.list_records("alice")
            self.assertFalse((root / "characters" / "alice").exists())
            stats = memory.stats("alice")
            self.assertFalse(stats["available"])

    def test_escape_sequences_are_sanitized_in_memory_views(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = MemoryStore(character_id="alice", root=root)
            store.write(
                MemoryRecordDraft(
                    character_id="alice",
                    content="前\x1b]0;evil\x07后\x1b[31m红\x1b[0m",
                    summary="摘\x1b]52;c;secret\x07要",
                    keywords=["红\x1b[1m石"],
                )
            )
            memory = MemoryService(root)
            preview = memory.list_records("alice", limit=1)[0]
            self.assertEqual(preview["content_preview"], "前后红")
            self.assertEqual(preview["summary"], "摘要")
            self.assertEqual(preview["keywords"], ["红石"])

            hits = memory.search("alice", "后")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["content_preview"], "前后红")

            full = memory.get_record("alice", preview["id"])
            self.assertEqual(full["content"], "前后红")
            self.assertEqual(full["summary"], "摘要")
            serialized = json.dumps(full, ensure_ascii=False)
            self.assertNotIn("\x1b", serialized)
            self.assertNotIn("\x07", serialized)

    def test_large_record_reports_full_length_without_loading_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = MemoryStore(character_id="alice", root=root)
            record = store.write(
                MemoryRecordDraft(character_id="alice", content="大" * 120_000, summary="big")
            )
            memory = MemoryService(root)
            preview = memory.list_records("alice", limit=1)[0]
            self.assertEqual(preview["content_chars"], 120_000)
            self.assertTrue(preview["content_truncated"])
            self.assertLessEqual(len(preview["content_preview"]), services.MAX_PREVIEW_CHARS)

            full = memory.get_record("alice", record.id)
            self.assertEqual(full["content_chars"], 120_000)
            self.assertTrue(full["content_truncated"])
            self.assertLessEqual(len(full["content"]), services.MAX_RECORD_CHARS)


class DebugChannelTests(unittest.TestCase):
    def _channel(self, root: Path) -> DebugInputChannel:
        _write(
            root / "config" / "15_debug_input.toml",
            '[debug_input]\n'
            'enabled = true\n'
            'inbox = "data/debug/inbox.jsonl"\n'
            'outbox = "data/debug/outbox.jsonl"\n',
        )
        return DebugInputChannel(root)

    def test_send_text_and_command_use_allowlisted_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            channel = self._channel(root)
            self.assertEqual(channel.paths["inbox"], "data/debug/inbox.jsonl")

            sent = channel.send_text("hello", mode="turn", interrupt=True)
            self.assertEqual(sent["mode"], "turn")
            self.assertTrue(sent["interrupt"])
            self.assertEqual(len(sent["debug_id"]), 12)

            channel.send_command("state")
            records = channel.read_inbox(limit=10)
            self.assertEqual([record["mode"] for record in records], ["turn", "command"])
            self.assertEqual(records[1]["text"], "state")

    def test_invalid_modes_commands_and_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            channel = self._channel(Path(tmp))
            with self.assertRaises(services.TuiServiceError):
                channel.send_text("x", mode="shell")
            with self.assertRaises(services.TuiServiceError):
                channel.send_command("rm -rf /")
            with self.assertRaises(ValueError):
                channel.send_text("")
            with self.assertRaises(ValueError):
                channel.send_text("\x1b]0;title\x07")
            with self.assertRaises(services.TuiServiceError):
                channel.send_text("x", debug_id="bad id")

    def test_inbox_outside_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "project"
            root.mkdir()
            outside = base / "outside-inbox.jsonl"
            config = {"debug_input": {"inbox": str(outside), "outbox": "data/debug/outbox.jsonl"}}
            with self.assertRaises(UnsafePathError):
                DebugInputChannel(root, config=config)


class DebugRunServiceTests(unittest.TestCase):
    def _run(self, root: Path) -> Path:
        run = root / "test_runs" / "run_a"
        _write_json(
            run / "run.json",
            {"character": "alice", "output_mode": "life-debug", "created_at": "2026-01-01T00:00:00+08:00"},
        )
        _write(
            run / "lifecycle_trace.jsonl",
            _jsonl([{"ts": str(index), "event": "life.tick", "tool": "say"} for index in range(5)]),
        )
        _write(
            run / "thinking" / "events.jsonl",
            _jsonl(
                [
                    {"ts": "1", "event": "life.thought", "content": "x" * 6000},
                    {"ts": "2", "event": "life.thought", "api_key": "sk-secret-12345678"},
                ]
            ),
        )
        _write(run / "tools" / "say" / "events.jsonl", _jsonl([{"ts": "1", "event": "tool.after", "tool": "say"}]))
        return run

    def test_list_read_summary_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._run(root)
            service = DebugRunService(root)

            runs = service.list_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0].run_id, "run_a")
            self.assertEqual(runs[0].kind, "test_runs")
            self.assertEqual(runs[0].character, "alice")

            events = service.read_events("run_a", stream="thinking", limit=2)
            self.assertEqual(len(events), 2)
            self.assertEqual(events[1]["api_key"], services.REDACTED)
            self.assertLessEqual(len(events[0]["content"]), services.MAX_EVENT_TEXT_CHARS)

            tool_events = service.read_events("run_a", stream="tool:say")
            self.assertEqual(tool_events[0]["event"], "tool.after")

            summary = service.summary("run_a")
            self.assertEqual(summary["kind"], "test_runs")
            self.assertEqual(summary["streams"]["lifecycle"]["lines"], 5)
            self.assertTrue(summary["streams"]["thinking"]["exists"])

    def test_invalid_run_and_stream_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._run(root)
            service = DebugRunService(root)
            with self.assertRaises(UnsafePathError):
                service.read_events("../run_a")
            with self.assertRaises(UnsafePathError):
                service.read_events("run_a", stream="tool:../escape")
            with self.assertRaises(services.TuiServiceError):
                service.read_events("run_a", stream="shell")
            with self.assertRaises(services.TuiServiceError):
                service.summary("missing-run")

    def test_terminal_escapes_are_removed_from_event_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "test_runs" / "esc_run"
            _write_json(run / "run.json", {"character": "alice", "output_mode": "life-debug"})
            _write(
                run / "all" / "events.jsonl",
                _jsonl(
                    [
                        {
                            "ts": "1",
                            "event": "life.tick",
                            "message": "\x1b]0;window-title\x07ok",
                            "data": {"value": "\x1b[31mred\x1b[0m"},
                            "\x1b[1mkey\x1b[0m": "plain",
                        }
                    ]
                ),
            )
            events = DebugRunService(root).read_events("esc_run", limit=5)
            self.assertEqual(events[0]["message"], "ok")
            self.assertEqual(events[0]["data"]["value"], "red")
            self.assertIn("key", events[0])
            serialized = json.dumps(events, ensure_ascii=False)
            self.assertNotIn("\x1b", serialized)


class TailReadTests(unittest.TestCase):
    def test_tail_lines_reads_backwards_and_honors_byte_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.log"
            with path.open("w", encoding="utf-8") as file:
                file.write("leading " + "x" * 50_000 + "\n")
                for index in range(2_000):
                    file.write(f"line-{index:04d}\n")
            lines = services._tail_lines(path, 3, max_bytes=4096)
            self.assertEqual(lines, ["line-1997", "line-1998", "line-1999"])

    def test_log_and_event_tails_never_call_full_file_readers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "logs" / "cli-big.log", "header\n" + "".join(f"line-{i}\n" for i in range(5_000)))
            run = root / "debug_runs" / "big_run"
            _write_json(run / "run.json", {"character": "alice"})
            _write(
                run / "all" / "events.jsonl",
                _jsonl([{"ts": str(index), "event": "life.tick"} for index in range(5_000)]),
            )
            with mock.patch.object(
                Path, "read_text", side_effect=AssertionError("full-file read")
            ), mock.patch.object(
                Path, "read_bytes", side_effect=AssertionError("full-file read")
            ):
                lines = LogService(root).tail_lines("cli-big.log", limit=2)
                events = DebugRunService(root).read_events("big_run", limit=2)
            self.assertEqual(lines, ["line-4998", "line-4999"])
            self.assertEqual([event["ts"] for event in events], ["4998", "4999"])


class LogServiceTests(unittest.TestCase):
    def test_list_and_tail_redact_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "logs" / "cli-1.log",
                "api_key=supersecret\n"
                "Authorization: Bearer abcdef\n"
                "url=https://user:password@example.com/path\n"
                "normal line\n",
            )
            _write(root / "logs" / "notes.txt", "ignore me")
            service = LogService(root)

            listed = service.list_logs()
            self.assertEqual([item.name for item in listed], ["cli-1.log"])
            tail = service.tail("cli-1.log", limit=10)
            self.assertNotIn("supersecret", tail)
            self.assertNotIn("abcdef", tail)
            self.assertNotIn("password@", tail)
            self.assertIn("normal line", tail)

    def test_path_fragments_and_missing_logs_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "logs" / "cli-1.log", "x\n")
            service = LogService(root)
            with self.assertRaises(UnsafePathError):
                service.tail("../cli-1.log")
            with self.assertRaises(UnsafePathError):
                service.tail("sub/cli-1.log")
            with self.assertRaises(services.TuiServiceError):
                service.tail("missing.log")

    def test_terminal_escapes_are_removed_from_log_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "logs" / "cli-esc.log",
                "\x1b]0;window-title\x07hello \x1b[31mred\x1b[0m\n"
                "second \x1b]52;c;Y2xpcGJvYXJk\x07line\n",
            )
            lines = LogService(root).tail_lines("cli-esc.log", limit=5)
            self.assertFalse(any("\x1b" in line for line in lines))
            self.assertTrue(any("hello red" in line for line in lines))
            self.assertFalse(any("window-title" in line for line in lines))
            self.assertFalse(any("Y2xpcGJvYXJk" in line for line in lines))


class ToolCatalogServiceTests(unittest.TestCase):
    def test_catalog_reads_manifests_without_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(
                root / "kokoro" / "action" / "tools" / "say" / "manifest.toml",
                'id = "say"\n'
                'name = "say"\n'
                'actions = ["say", "wait"]\n'
                'description = "Speak outward."\n'
                "needs_prepare_llm = true\n"
                "needs_after_llm = true\n",
            )
            _write(
                root / "kokoro" / "action" / "tools" / "memory" / "manifest.toml",
                'id = "memory"\n'
                'actions = ["search_memory"]\n'
                'description = "Long-term memory."\n',
            )
            _write(
                root / "kokoro" / "action" / "tools" / "broken" / "manifest.toml",
                "not = [valid toml\n",
            )
            catalog = ToolCatalogService(root, default_enabled_actions={"say"}).catalog()
            self.assertEqual([tool.id for tool in catalog], ["memory", "say"])
            say = catalog[1]
            self.assertEqual(say.actions, ("say", "wait"))
            self.assertTrue(say.needs_prepare_llm)
            self.assertTrue(say.default_enabled)
            self.assertFalse(catalog[0].default_enabled)


class RuntimeSupervisorTests(unittest.TestCase):
    def _root(self, tmp: str) -> Path:
        root = Path(tmp)
        _write(root / "cli.py", "# placeholder entrypoint for argv tests\n")
        return root

    def test_build_argv_is_fixed_and_uses_cli_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = RuntimeSupervisor(root)
            argv = supervisor.build_argv(RuntimeLaunchOptions(character="alice"))
            self.assertEqual(argv[0], sys.executable)
            self.assertEqual(Path(argv[1]), (root / "cli.py").resolve())
            self.assertEqual(argv[2:6], ["--output-mode", "full", "-c", "alice"])
            self.assertIn("--no-stt", argv)
            self.assertIn("--no-tts", argv)
            self.assertIn("--debug-input", argv)
            self.assertNotIn("--qq", argv)

            with self.assertRaises(services.TuiServiceError):
                supervisor.build_argv(RuntimeLaunchOptions(output_mode="tui"))
            with self.assertRaises(UnsafePathError):
                supervisor.build_argv(RuntimeLaunchOptions(character="../alice"))
            with self.assertRaises(UnsafePathError):
                supervisor.build_argv(
                    RuntimeLaunchOptions(debug_run=True, debug_run_dir="../outside")
                )
            with self.assertRaises(services.TuiServiceError):
                supervisor.build_argv(RuntimeLaunchOptions(out_dir="test_runs/x"))
            with self.assertRaises(services.TuiServiceError):
                RuntimeSupervisor(root, python_executable="/bin/sh")

    def test_start_redirects_output_and_stop_terminates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = RuntimeSupervisor(root, popen_factory=_fake_factory())
            status = supervisor.start(RuntimeLaunchOptions(character="alice"))
            process = _FakeProcess.instances[-1]

            self.assertTrue(status.running)
            self.assertEqual(status.pid, 4242)
            self.assertTrue(status.log_path.startswith("logs/"))
            self.assertTrue(status.log_open)
            self.assertEqual(process.kwargs["cwd"], str(root.resolve()))
            self.assertEqual(process.kwargs["stdin"], subprocess.DEVNULL)
            self.assertEqual(process.kwargs["stderr"], subprocess.STDOUT)
            self.assertNotIn("shell", process.kwargs)
            self.assertEqual(Path(process.kwargs["stdout"].name), root.resolve() / status.log_path)

            with self.assertRaises(RuntimeBusyError):
                supervisor.start(RuntimeLaunchOptions(character="alice"))

            stopped = supervisor.stop()
            self.assertFalse(stopped.running)
            self.assertFalse(stopped.log_open)
            self.assertEqual(stopped.returncode, 0)
            self.assertEqual(process.terminated, 1)
            self.assertTrue((root / stopped.log_path).is_file())

            # Idempotent shutdown.
            again = supervisor.stop()
            self.assertFalse(again.running)
            self.assertEqual(process.terminated, 1)

    def test_kill_path_when_terminate_times_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = RuntimeSupervisor(root, popen_factory=_fake_factory([True, False]))
            supervisor.start(RuntimeLaunchOptions(character="alice"))
            process = _FakeProcess.instances[-1]
            status = supervisor.stop(timeout=0.1, kill_timeout=0.1)
            self.assertEqual(process.terminated, 1)
            self.assertEqual(process.killed, 1)
            self.assertFalse(status.running)
            self.assertEqual(status.returncode, -9)

    def test_send_requires_running_and_writes_debug_inbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = RuntimeSupervisor(root, popen_factory=_fake_factory())
            with self.assertRaises(RuntimeBusyError):
                supervisor.send("hello")

            supervisor.start(RuntimeLaunchOptions(character="alice"))
            sent = supervisor.send("hello", mode="turn")
            self.assertEqual(sent["text"], "hello")
            records = DebugInputChannel(root).read_inbox(limit=10)
            self.assertEqual(records[-1]["text"], "hello")
            supervisor.stop()

    def test_send_rejected_when_debug_input_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = RuntimeSupervisor(root, popen_factory=_fake_factory())
            supervisor.start(RuntimeLaunchOptions(character="alice", debug_input=False))
            with self.assertRaises(RuntimeBusyError):
                supervisor.send("hello")
            supervisor.stop()

    def test_text_mode_requires_input_file_and_validates_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = RuntimeSupervisor(root)
            with self.assertRaises(services.TuiServiceError):
                supervisor.build_argv(RuntimeLaunchOptions(output_mode="text"))

            input_file = _write(root / "turns.txt", "hello\n")
            argv = supervisor.build_argv(
                RuntimeLaunchOptions(output_mode="text", input_file=str(input_file))
            )
            self.assertEqual(
                Path(argv[argv.index("--input-file") + 1]), input_file.resolve()
            )
            with self.assertRaises(UnsafePathError):
                supervisor.build_argv(
                    RuntimeLaunchOptions(output_mode="text", input_file="../outside.txt")
                )
            with self.assertRaises(services.TuiServiceError):
                supervisor.build_argv(
                    RuntimeLaunchOptions(input_file=str(input_file))
                )

            for bad_duration in (float("nan"), float("inf"), -1.0, 90_000.0):
                with self.assertRaises(services.TuiServiceError):
                    supervisor.build_argv(
                        RuntimeLaunchOptions(
                            output_mode="life-debug", duration_seconds=bad_duration
                        )
                    )
            with self.assertRaises(services.TuiServiceError):
                supervisor.build_argv(
                    RuntimeLaunchOptions(output_mode="life-debug", ticks="not-a-number")  # type: ignore[arg-type]
                )

    def test_preflight_reports_missing_entrypoint_without_spawning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            supervisor = RuntimeSupervisor(root, popen_factory=_fake_factory())
            report = supervisor.preflight()
            self.assertFalse(report["ok"])
            self.assertTrue(any("cli.py" in issue for issue in report["issues"]))
            self.assertEqual(_FakeProcess.instances, [])

    def test_start_failure_is_reported_and_cleans_log_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)

            def failing_factory(argv, **kwargs):
                raise OSError("simulated spawn failure")

            supervisor = RuntimeSupervisor(root, popen_factory=failing_factory)
            with self.assertRaises(services.TuiServiceError) as raised:
                supervisor.start(RuntimeLaunchOptions(character="alice"))
            self.assertIn("failed to start runtime", str(raised.exception))
            self.assertFalse(supervisor.is_running)
            self.assertEqual(list((root / "logs").glob("tui-runtime-*.log")), [])

    def test_supervised_child_stays_alive_with_closed_stdin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            _write(
                root / "cli.py",
                "import sys\n"
                "import time\n"
                "print('\\x1b]0;evil\\x07runtime-alive', flush=True)\n"
                "line = sys.stdin.readline()\n"
                "print('stdin=' + ('closed' if line == '' else line.strip()), flush=True)\n"
                "time.sleep(30)\n",
            )
            supervisor = RuntimeSupervisor(root)
            try:
                status = supervisor.start(RuntimeLaunchOptions(character="alice"))
                self.assertTrue(status.running)
                time.sleep(0.6)
                self.assertTrue(supervisor.is_running)
                self.assertIsNone(supervisor.status().returncode)
                raw_log = (root / status.log_path).read_text(encoding="utf-8")
                self.assertIn("runtime-alive", raw_log)
                self.assertIn("stdin=closed", raw_log)
                self.assertNotIn("\x1b", supervisor.log_tail())
                self.assertIn("runtime-alive", supervisor.log_tail())
            finally:
                stopped = supervisor.stop(timeout=3.0, kill_timeout=3.0)
            self.assertFalse(stopped.running)
            self.assertFalse(stopped.log_open)

    def test_module_start_runtime_returns_owning_supervisor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            supervisor = start_runtime(
                RuntimeLaunchOptions(character="alice"),
                root=root,
                popen_factory=_fake_factory(),
            )
            self.assertTrue(supervisor.is_running)
            supervisor.stop()
            self.assertFalse(supervisor.is_running)

    def test_real_child_stdout_lands_in_run_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp)
            _write(
                root / "cli.py",
                "import sys\nprint('hello-from-cli')\nsys.exit(0)\n",
            )
            supervisor = RuntimeSupervisor(root)
            supervisor.start(RuntimeLaunchOptions(character="alice"))
            deadline = time.monotonic() + 10.0
            while supervisor.is_running and time.monotonic() < deadline:
                time.sleep(0.02)
            status = supervisor.stop()
            self.assertFalse(status.running)
            self.assertFalse(status.log_open)
            log_text = (root / status.log_path).read_text(encoding="utf-8")
            self.assertIn("hello-from-cli", log_text)

    def test_hub_wires_services_for_a_temp_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "config" / "00.toml", 'llm_model = "m"\n')
            hub = TuiServices.create(root)
            self.assertEqual(hub.root, root.resolve())
            self.assertEqual(hub.config.snapshot().files, ("00.toml",))
            self.assertEqual(hub.runtime.root, root.resolve())
            self.assertFalse(hub.runtime.is_running)


if __name__ == "__main__":
    unittest.main()
