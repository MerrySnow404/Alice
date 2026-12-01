"""Tests for the standard-library TUI frontend.

No real runtime, characters, memory database, or external service is touched:
the integration test builds a throwaway project root with temp files, and the
other tests use in-memory fake backends and fake streams.
"""

from __future__ import annotations

import io
import json
import tempfile
import types
import unittest
from pathlib import Path

from kokoro.tui.app import (
    ServicesBackend,
    TerminalCapabilities,
    TuiApp,
    detect_capabilities,
    display_width,
    is_secret_key,
    load_backend,
    redact_text,
    redact_value,
    render_table,
    run_tui,
    truncate_display,
)
from kokoro.tui.services import TuiServices


class _Stream(io.StringIO):
    def __init__(self, tty: bool = False) -> None:
        super().__init__()
        self._tty = tty

    @property
    def encoding(self) -> str:
        return "utf-8"

    def isatty(self) -> bool:
        return self._tty


class _KeyReader:
    def __init__(self, keys: list[str]) -> None:
        self.keys = list(keys)

    def __enter__(self) -> "_KeyReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read_key(self, timeout: float | None = None) -> str | None:
        return self.keys.pop(0) if self.keys else None


class _FakeBackend:
    def __init__(self) -> None:
        self.snapshot_calls: list[dict] = []
        self.started = False
        self.stopped = False
        self.closed = False
        self.start_character = ""
        self.runtime_running = False

    def snapshot(self, **context) -> dict:
        self.snapshot_calls.append(dict(context))
        page = context.get("page", "dashboard")
        health = {"ok": True, "backend": "fake"}
        if page == "dashboard":
            return {
                "dashboard": {
                    "character": context.get("character_id", "alice"),
                    "runtime": {"running": self.runtime_running, "pid": 123 if self.runtime_running else None},
                    "characters": 1,
                    "memory": {"total": 2, "active": 2, "available": True},
                    "config": {"files": ["00.toml"]},
                    "tools": 1,
                    "logs": 1,
                    "debug_runs": 1,
                },
                "health": health,
            }
        if page == "characters":
            return {
                "characters": {
                    "items": [
                        {
                            "id": "alice",
                            "name": "Alice",
                            "description": "公开摘要",
                            "personality": "PRIVATE PERSONALITY",
                            "background": "PRIVATE BACKGROUND",
                            "system_prompt_template": "PRIVATE PROMPT",
                            "example_dialogue": "PRIVATE DIALOGUE",
                        },
                        {
                            "id": "lerwa",
                            "name": "雪吱",
                            "description": "第二个角色",
                        },
                    ]
                },
                "health": health,
            }
        if page == "runtime":
            return {
                "runtime": {
                    "status": {
                        "running": self.runtime_running,
                        "pid": 123 if self.runtime_running else None,
                        "returncode": None,
                        "character": self.start_character or context.get("character_id", "alice"),
                        "output_mode": "full",
                        "started_at": "",
                        "ended_at": "",
                        "log_path": "",
                    }
                },
                "health": health,
            }
        if page == "config":
            return {
                "config": {
                    "values": {
                        "deepseek_api_key": "sk-SECRETVALUE",
                        "tts_voice_id": "voice-1",
                        "llm": {
                            "deepseek_api_key": "sk-SECRETVALUE",
                            "max_tokens": 99,
                            "base_url": "http://user:pass@host/v1?token=abc",
                        },
                    },
                    "files": ["03_llm.toml"],
                    "local_json_present": True,
                },
                "health": health,
            }
        if page == "memory":
            return {
                "memory": {
                    "items": [
                        {
                            "created_at": "2026-01-01T00:00:00",
                            "record_form": "event",
                            "summary": "memory text",
                        }
                    ],
                    "stats": {"total": 1, "active": 1, "links": 0},
                    "query": context.get("query", ""),
                },
                "health": health,
            }
        if page == "events":
            return {
                "events": {
                    "run_id": context.get("run_id") or "run1",
                    "stream": context.get("stream", "all"),
                    "runs": [{"run_id": "run1"}],
                    "events": [
                        {
                            "ts": "2026-01-01T00:00:00",
                            "event": "life.tick",
                            "level": "info",
                            "message": "hello",
                        }
                    ],
                },
                "health": health,
            }
        if page == "logs":
            return {
                "logs": {
                    "name": context.get("log_name") or "cli.log",
                    "lines": ["line one", "line two"],
                    "logs": [{"name": "cli.log"}],
                },
                "health": health,
            }
        if page == "tools":
            return {
                "tools": {
                    "items": [
                        {
                            "name": "search_memory",
                            "actions": ["search_memory"],
                            "default_enabled": True,
                            "description": "search memory",
                        }
                    ]
                },
                "health": health,
            }
        return {"health": health}

    def start_runtime(self, character_id: str = "") -> dict:
        self.started = True
        self.start_character = character_id
        self.runtime_running = True
        return {"running": True, "pid": 123, "character": character_id}

    def stop_runtime(self) -> dict:
        self.stopped = True
        self.runtime_running = False
        return {"running": False}

    def close(self) -> None:
        self.closed = True


class _FailingStartBackend(_FakeBackend):
    """Start fails with an error message the UI must translate into a next step."""

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def start_runtime(self, character_id: str = "") -> dict:
        raise RuntimeError(self.message)


class _FakeRuntime:
    """Runtime supervisor stand-in that never spawns a process."""

    def __init__(self, *, running: bool = True, character: str = "alice") -> None:
        self.running = running
        self.character = character
        self.sent: list[dict] = []
        self.commands: list[str] = []
        self.stopped = False

    def status(self) -> dict:
        return {
            "running": self.running,
            "pid": 4242 if self.running else None,
            "returncode": None,
            "character": self.character,
            "output_mode": "full",
            "started_at": "",
            "ended_at": "",
            "log_path": "",
        }

    def send(self, text: str, *, mode: str = "turn", interrupt: bool = False) -> dict:
        record = {"mode": mode, "text": text, "debug_id": f"dbg-{len(self.sent) + 1}"}
        self.sent.append(record)
        return dict(record)

    def send_command(self, command: str) -> dict:
        self.commands.append(command)
        return {"mode": "command", "text": command, "debug_id": f"cmd-{len(self.commands)}"}

    def stop(self) -> dict:
        self.stopped = True
        self.running = False
        return self.status()


class _FakeDebugInput:
    def __init__(self, records: list[dict] | None = None) -> None:
        self.records = list(records or [])

    def read_outbox(self, *, limit: int = 50) -> list[dict]:
        return self.records[-limit:]


def _services_hub(
    root: Path,
    *,
    running: bool = True,
    character: str = "alice",
    outbox: list[dict] | None = None,
) -> TuiServices:
    hub = TuiServices.create(root=root, default_enabled_actions=())
    hub.runtime = _FakeRuntime(running=running, character=character)
    hub.debug_input = _FakeDebugInput(outbox)
    return hub


def _run_plain(backend: _FakeBackend, commands: str, character: str = "alice") -> tuple[int, str]:
    stdout = io.StringIO()
    result = run_tui(
        types.SimpleNamespace(character=character, tui_plain=True),
        backend=backend,
        stdin=io.StringIO(commands),
        stdout=stdout,
    )
    return result, stdout.getvalue()


class TextAndTableTests(unittest.TestCase):
    def test_cjk_display_width_and_truncation(self) -> None:
        self.assertEqual(display_width("中文"), 4)
        self.assertEqual(display_width("abc中文"), 7)
        rendered = truncate_display("中文中文中文", 7)
        self.assertLessEqual(display_width(rendered), 7)
        self.assertTrue(rendered.endswith("..."))

    def test_table_fits_requested_width_and_ascii_mode(self) -> None:
        rows = [
            ["alice", "Alice", "这是一段很长的中文公开摘要" * 3],
            ["lerwa", "雪吱", "short"],
        ]
        lines = render_table(
            ["ID", "名称", "公开摘要"],
            rows,
            width=60,
            ansi=False,
            unicode=False,
        )
        self.assertTrue(lines)
        for line in lines:
            self.assertLessEqual(display_width(line), 60)
            self.assertNotIn("─", line)
            self.assertNotIn("│", line)

    def test_table_ansi_lines_still_fit(self) -> None:
        lines = render_table(["ID", "名称"], [["alice", "Alice"]], width=40, ansi=True, unicode=True)
        for line in lines:
            self.assertLessEqual(display_width(line), 40)


class RedactionTests(unittest.TestCase):
    def test_secret_key_detection_avoids_token_counters(self) -> None:
        for key in ("deepseek_api_key", "vts_token", "qq.token", "password", "client_secret"):
            self.assertTrue(is_secret_key(key), key)
        for key in ("max_tokens", "prompt_tokens", "completion_tokens", "token_usage", "tts_voice_id"):
            self.assertFalse(is_secret_key(key), key)

    def test_nested_redaction_masks_keys_and_urls(self) -> None:
        payload = {
            "llm": {"deepseek_api_key": "sk-SECRETVALUE", "max_tokens": 99},
            "url": "http://user:pass@host/v1?api_key=zzz&safe=1",
        }
        text = json.dumps(redact_value(payload), ensure_ascii=False)
        self.assertNotIn("sk-SECRETVALUE", text)
        self.assertNotIn("user:pass", text)
        self.assertNotIn("zzz", text)
        self.assertIn("max_tokens", text)

    def test_text_redaction_handles_prefixed_keys_and_bearer_tokens(self) -> None:
        text = "client_secret=topsecret token=abc sk-live12345678 Authorization: Bearer abcdefgh123"
        cleaned = redact_text(text)
        for secret in ("topsecret", "token=abc", "sk-live12345678", "abcdefgh123"):
            self.assertNotIn(secret, cleaned)
        self.assertIn("***", cleaned)

    def test_config_page_never_prints_secret_values(self) -> None:
        backend = _FakeBackend()
        _result, output = _run_plain(backend, ":config\n:quit\n")
        self.assertNotIn("sk-SECRETVALUE", output)
        self.assertNotIn("user:pass", output)
        self.assertIn("***", output)
        self.assertIn("max_tokens", output)


class CommandAndSecurityTests(unittest.TestCase):
    def test_all_pages_render_and_private_character_prompts_are_absent(self) -> None:
        backend = _FakeBackend()
        commands = (
            ":dashboard\n"
            ":characters\n"
            ":runtime\n"
            ":config\n"
            ":memory\n"
            ":events\n"
            ":logs\n"
            ":tools\n"
            ":help\n"
            ":quit\n"
        )
        result, output = _run_plain(backend, commands)
        self.assertEqual(result, 0)
        for label in ("仪表盘", "角色", "运行时", "配置", "记忆", "事件", "工具", "帮助"):
            self.assertIn(label, output)
        self.assertIn("公开摘要", output)
        for secret in (
            "PRIVATE PERSONALITY",
            "PRIVATE BACKGROUND",
            "PRIVATE PROMPT",
            "PRIVATE DIALOGUE",
            "sk-SECRETVALUE",
        ):
            self.assertNotIn(secret, output)
        self.assertTrue(backend.closed)

    def test_dangerous_and_unknown_commands_are_rejected(self) -> None:
        backend = _FakeBackend()
        result, output = _run_plain(backend, ":!echo pwned\n:shell whoami\n:quit\n")
        self.assertEqual(result, 0)
        self.assertIn("安全边界", output)
        self.assertNotIn("pwned", output)
        self.assertNotIn("whoami", output)
        self.assertFalse(backend.started)

    def test_start_requires_explicit_confirmation(self) -> None:
        backend = _FakeBackend()
        _result, output = _run_plain(backend, ":start\nn\n:quit\n")
        self.assertIn("确认启动", output)
        self.assertFalse(backend.started)

        backend = _FakeBackend()
        result, output = _run_plain(backend, ":start\ny\n:stop\ny\n:quit\n")
        self.assertEqual(result, 0)
        self.assertTrue(backend.started)
        self.assertTrue(backend.stopped)
        self.assertEqual(backend.start_character, "alice")

    def test_run_stream_log_and_query_context_reach_backend(self) -> None:
        backend = _FakeBackend()
        commands = (
            ":run run1\n"
            ":stream thinking\n"
            ":log cli.log\n"
            ":memory 红石\n"
            ":quit\n"
        )
        _result, output = _run_plain(backend, commands)
        self.assertIn("run1", output)
        self.assertIn("thinking", output)
        self.assertIn("cli.log", output)
        contexts = backend.snapshot_calls
        self.assertTrue(any(call.get("run_id") == "run1" for call in contexts))
        self.assertTrue(any(call.get("stream") == "thinking" for call in contexts))
        self.assertTrue(any(call.get("log_name") == "cli.log" for call in contexts))
        self.assertTrue(any(call.get("query") == "红石" for call in contexts))

    def test_slash_prefix_searches_memory_in_plain_mode(self) -> None:
        backend = _FakeBackend()
        _result, output = _run_plain(backend, "/红石\n:quit\n")
        self.assertIn("记忆", output)
        self.assertTrue(any(call.get("query") == "红石" for call in backend.snapshot_calls))

    def test_select_character_updates_local_state(self) -> None:
        backend = _FakeBackend()
        _result, output = _run_plain(backend, ":select lerwa\n:quit\n")
        self.assertIn("lerwa", output)
        self.assertTrue(any(call.get("character_id") == "lerwa" for call in backend.snapshot_calls))


class TerminalModeTests(unittest.TestCase):
    def test_non_tty_uses_plain_mode(self) -> None:
        caps = detect_capabilities(_Stream(False), _Stream(False), environ={})
        self.assertFalse(caps.interactive)
        self.assertFalse(caps.ansi)
        self.assertIn("interactive", caps.reason)

    def test_capable_terminal_selects_ansi_layout(self) -> None:
        caps = detect_capabilities(
            _Stream(True),
            _Stream(True),
            environ={"COLUMNS": "100", "LINES": "30", "TERM": "xterm-256color"},
        )
        self.assertTrue(caps.interactive)
        self.assertTrue(caps.ansi)
        self.assertTrue(caps.unicode)
        self.assertEqual((caps.width, caps.height), (100, 30))

    def test_no_color_forces_plain_output(self) -> None:
        caps = detect_capabilities(
            _Stream(True),
            _Stream(True),
            environ={
                "COLUMNS": "100",
                "LINES": "30",
                "TERM": "xterm-256color",
                "NO_COLOR": "1",
            },
        )
        self.assertFalse(caps.interactive)
        self.assertFalse(caps.ansi)

    def test_small_terminal_degrades_to_plain(self) -> None:
        caps = detect_capabilities(
            _Stream(True),
            _Stream(True),
            environ={"COLUMNS": "40", "LINES": "10", "TERM": "xterm-256color"},
        )
        self.assertFalse(caps.interactive)
        self.assertIn("too small", caps.reason)

    def test_interactive_mode_uses_alternate_screen_and_ansi(self) -> None:
        backend = _FakeBackend()
        stdout = io.StringIO()
        result = run_tui(
            types.SimpleNamespace(character="alice"),
            backend=backend,
            stdin=io.StringIO(""),
            stdout=stdout,
            capabilities=TerminalCapabilities(True, True, True, 100, 30, ""),
            key_reader=_KeyReader(["2", "3", "q"]),
        )
        text = stdout.getvalue()
        self.assertEqual(result, 0)
        self.assertIn("\x1b[?1049h", text)
        self.assertIn("\x1b[?1049l", text)
        self.assertIn("\x1b[", text)
        self.assertIn("Alice", text)
        self.assertTrue(backend.closed)

    def test_command_line_editor_accepts_colon_commands(self) -> None:
        backend = _FakeBackend()
        stdout = io.StringIO()
        reader = _KeyReader([":", "c", "o", "n", "f", "i", "g", "ENTER", "q"])
        result = run_tui(
            types.SimpleNamespace(character="alice"),
            backend=backend,
            stdin=io.StringIO(""),
            stdout=stdout,
            capabilities=TerminalCapabilities(True, True, True, 100, 30, ""),
            key_reader=reader,
        )
        self.assertEqual(result, 0)
        self.assertTrue(any(call.get("page") == "config" for call in backend.snapshot_calls))


class BackendIntegrationTests(unittest.TestCase):
    def test_loader_uses_services_with_explicit_temp_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "config" / "00.toml").write_text("user_name = \"Tester\"\n", encoding="utf-8")
            backend = load_backend(types.SimpleNamespace(tui_root=str(root)))
            self.assertIsInstance(backend, ServicesBackend)
            self.assertEqual(backend.hub.root, root.resolve())

    def test_services_backend_starts_with_safe_options_and_stops_on_close(self) -> None:
        class FakeConfig:
            def snapshot(self) -> dict:
                return {"values": {"tool_calling": {"tools": ["search_memory"]}}}

        class FakeRuntime:
            def __init__(self) -> None:
                self.options = None
                self.stopped = False

            def start(self, options) -> dict:
                self.options = options
                return {"running": True, "pid": 123, "character": options.character}

            def stop(self) -> dict:
                self.stopped = True
                return {"running": False}

        class FakeHub:
            config = FakeConfig()
            runtime = FakeRuntime()

        hub = FakeHub()
        backend = ServicesBackend(hub)
        result = backend.start_runtime("lerwa")
        self.assertTrue(result["running"])
        self.assertEqual(hub.runtime.options.character, "lerwa")
        self.assertTrue(hub.runtime.options.no_stt)
        self.assertTrue(hub.runtime.options.no_tts)
        self.assertTrue(hub.runtime.options.no_portrait)
        self.assertTrue(hub.runtime.options.no_screen_watch)
        self.assertFalse(hub.runtime.options.qq)
        backend.close()
        self.assertTrue(hub.runtime.stopped)

    def test_real_services_hub_renders_temp_fixture_without_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "config" / "00.toml").write_text(
                "[tool_calling]\ntools = [\"search_memory\"]\n\n"
                "[llm]\ndeepseek_api_key = \"sk-SECRETVALUE\"\nmax_tokens = 42\n",
                encoding="utf-8",
            )
            (root / "characters" / "alice").mkdir(parents=True)
            (root / "characters" / "alice" / "alice.json").write_text(
                json.dumps(
                    {
                        "name": "Alice",
                        "description": "公开摘要",
                        "personality": "PRIVATE PERSONALITY",
                        "system_prompt_template": "PRIVATE PROMPT",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (root / "logs").mkdir()
            (root / "logs" / "cli-test.log").write_text(
                "line one api_key=sk-SECRETVALUE\nline two\n",
                encoding="utf-8",
            )
            run_dir = root / "debug_runs" / "run1"
            (run_dir / "all").mkdir(parents=True)
            (run_dir / "run.json").write_text(
                json.dumps({"character": "alice", "output_mode": "life-debug"}),
                encoding="utf-8",
            )
            (run_dir / "all" / "events.jsonl").write_text(
                json.dumps(
                    {
                        "ts": "2026-01-01T00:00:00",
                        "event": "life.tick",
                        "level": "info",
                        "message": "hello",
                        "data": {"api_key": "sk-SECRETVALUE"},
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            hub = TuiServices.create(root=root, default_enabled_actions=())
            stdout = io.StringIO()
            result = run_tui(
                types.SimpleNamespace(character="alice", tui_plain=True),
                backend=hub,
                stdin=io.StringIO(
                    ":dashboard\n:characters\n:runtime\n:config\n:memory\n"
                    ":events\n:logs\n:tools\n:help\n:quit\n"
                ),
                stdout=stdout,
            )
            output = stdout.getvalue()
            self.assertEqual(result, 0)
            self.assertIn("公开摘要", output)
            self.assertIn("hello", output)
            self.assertIn("line two", output)
            self.assertNotIn("PRIVATE PERSONALITY", output)
            self.assertNotIn("PRIVATE PROMPT", output)
            self.assertNotIn("sk-SECRETVALUE", output)


class AppDirectTests(unittest.TestCase):
    def test_handle_key_navigation_and_scroll(self) -> None:
        app = TuiApp(backend=_FakeBackend(), capabilities=TerminalCapabilities(True, True, True, 100, 30, ""))
        app.handle_key("2")
        self.assertEqual(app.page, "characters")
        app.handle_key("j")
        self.assertEqual(app._selected, 1)
        app.handle_key("r")
        app.handle_key("q")
        self.assertFalse(app._running)

    def test_initial_log_page_routes_to_events_log_view(self) -> None:
        app = TuiApp(
            backend=_FakeBackend(),
            initial_page="logs",
            capabilities=TerminalCapabilities(False, False, True, 100, 30, "plain"),
        )
        self.assertEqual(app.page, "events")
        self.assertEqual(app.log_mode, "logs")
        self.assertIn("日志", app.render_screen(plain=True))

    def test_page_specific_snapshot_is_not_mistaken_for_global_state(self) -> None:
        class PageOnlyBackend:
            def snapshot(self, *, page: str = "dashboard", **_context) -> dict:
                if page == "dashboard":
                    return {
                        "runtime": {"running": False},
                        "characters": 2,
                        "tools": 1,
                        "health": {"ok": True},
                    }
                return {"health": {"ok": True}}

            def close(self) -> None:
                return None

        app = TuiApp(
            backend=PageOnlyBackend(),
            initial_page="dashboard",
            capabilities=TerminalCapabilities(False, False, True, 100, 30, "plain"),
        )
        app.refresh()
        rendered = app.render_screen(plain=True)
        self.assertIn("角色数", rendered)
        self.assertIn("2", rendered)
        self.assertNotIn("尚无仪表盘数据", rendered)


class RuntimeControlTests(unittest.TestCase):
    def test_startup_warning_and_help_show_real_control_commands(self) -> None:
        _result, output = _run_plain(_FakeBackend(), ":help\n:quit\n")
        for needle in ("外部服务", "角色记忆", "调试输入"):
            self.assertIn(needle, output)
        for command in (":turn", ":event", ":cancel", ":state", ":outbox", ":set"):
            self.assertIn(command, output)
        self.assertIn("白名单", output)
        self.assertIn("重启", output)

    def test_turn_and_event_require_running_tui_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=False)
            result, output = _run_plain(hub, ":turn 你好\ny\n:event 外部事件\ny\n:quit\n")
        self.assertEqual(result, 0)
        self.assertIn("未运行", output)
        self.assertIn(":start", output)
        self.assertEqual(hub.runtime.sent, [])

    def test_turn_event_cancel_state_outbox_use_debug_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(
                Path(temp),
                running=True,
                character="alice",
                outbox=[
                    {
                        "ts": "2026-01-01T00:00:00",
                        "mode": "turn",
                        "text": "done alice",
                        "debug_id": "dbg-1",
                    }
                ],
            )
            result, output = _run_plain(
                hub,
                ":turn 你好\ny\n:event 外部事件\ny\n:cancel\n:state\n:outbox 5\n:quit\n",
            )
        self.assertEqual(result, 0)
        self.assertEqual(
            [(item["mode"], item["text"]) for item in hub.runtime.sent],
            [("turn", "你好"), ("event", "外部事件")],
        )
        self.assertEqual(hub.runtime.commands, ["cancel", "state"])
        self.assertIn("done alice", output)
        self.assertIn("outbox", output)
        self.assertIn("可能触发", output)

    def test_control_is_blocked_when_running_character_differs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="lerwa")
            result, output = _run_plain(hub, ":turn 你好\ny\n:quit\n")
            self.assertIn("不一致", output)
            self.assertEqual(hub.runtime.sent, [])

            result, output = _run_plain(hub, ":select lerwa\n:turn 你好\ny\n:quit\n")
        self.assertEqual(result, 0)
        self.assertEqual(len(hub.runtime.sent), 1)
        self.assertEqual(hub.runtime.sent[0]["text"], "你好")

    def test_start_refuses_second_child_when_already_running(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="alice")
            result, output = _run_plain(hub, ":start\n:quit\n")
        self.assertEqual(result, 0)
        self.assertIn("已在运行", output)
        self.assertFalse(hub.runtime.stopped)


class SpeechSimulationTests(unittest.TestCase):
    def test_speech_requires_confirmation_before_sending(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="alice")
            result, output = _run_plain(hub, ":speech 你好\nn\n:quit\n")
        self.assertEqual(result, 0)
        self.assertEqual(hub.runtime.sent, [])
        self.assertIn("语音识别", output)
        self.assertIn("按语音识别转写递交", output)
        self.assertIn("不接麦克风", output)
        self.assertIn("已取消", output)
        self.assertIn("y/N", output)

    def test_speech_confirmation_sends_speech_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="alice")
            result, output = _run_plain(hub, ":speech 你好\nn\n:speech 你好\ny\n:quit\n")
            sent = list(hub.runtime.sent)
        self.assertEqual(result, 0)
        self.assertEqual([(item["mode"], item["text"]) for item in sent], [("speech", "你好")])
        self.assertIn("已按语音识别转写递交", output)
        self.assertIn("实时回复", output)
        self.assertIn("角色自行决定", output)

    def test_chinese_alias_uses_the_same_speech_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="alice")
            result, output = _run_plain(hub, ":说 晚安\ny\n:quit\n")
            sent = list(hub.runtime.sent)
        self.assertEqual(result, 0)
        self.assertEqual([(item["mode"], item["text"]) for item in sent], [("speech", "晚安")])
        self.assertIn("已按语音识别转写递交", output)

    def test_speech_blocked_when_running_character_differs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="lerwa")
            result, output = _run_plain(hub, ":speech 你好\ny\n:quit\n")
        self.assertEqual(result, 0)
        self.assertIn("不一致", output)
        self.assertEqual(hub.runtime.sent, [])

    def test_speech_gate_is_rechecked_at_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hub = _services_hub(Path(temp), running=True, character="alice")
            app = TuiApp(
                backend=ServicesBackend(hub),
                character_id="alice",
                capabilities=TerminalCapabilities(False, False, True, 100, 30, "plain"),
            )
            app.execute_command(":speech 你好")
            self.assertEqual(app._pending_confirm, "debug")
            hub.runtime.running = False
            app.execute_command("y")
            self.assertEqual(hub.runtime.sent, [])
            self.assertEqual(app._pending_debug, None)
            self.assertIn("未运行", app._notice)

    def test_services_backend_prefers_send_speech_then_send_text(self) -> None:
        class _Config:
            def snapshot(self) -> dict:
                return {"values": {}}

        class _Runtime:
            def __init__(self) -> None:
                self.calls: list[tuple] = []

            def send_speech(self, text: str) -> dict:
                self.calls.append(("send_speech", text))
                return {"debug_id": "speech-1"}

            def send_text(self, text: str, *, mode: str = "turn") -> dict:
                self.calls.append(("send_text", text, mode))
                return {"debug_id": "text-1"}

            def send(self, text: str, *, mode: str = "turn", interrupt: bool = False) -> dict:
                self.calls.append(("send", text, mode))
                return {"debug_id": "send-1"}

        hub = types.SimpleNamespace(config=_Config(), runtime=_Runtime())
        backend = ServicesBackend(hub)
        self.assertEqual(backend.send_speech("甲")["debug_id"], "speech-1")
        self.assertEqual(hub.runtime.calls, [("send_speech", "甲")])

        text_runtime = _Runtime()
        text_runtime.send_speech = None
        hub.runtime = text_runtime
        self.assertEqual(backend.send_speech("乙")["debug_id"], "text-1")
        self.assertEqual(text_runtime.calls, [("send_text", "乙", "speech")])

        send_runtime = _Runtime()
        send_runtime.send_speech = None
        send_runtime.send_text = None
        hub.runtime = send_runtime
        self.assertEqual(backend.send_speech("丙")["debug_id"], "send-1")
        self.assertEqual(send_runtime.calls, [("send", "丙", "speech")])

    def test_help_documents_speech_alias_and_boundaries(self) -> None:
        _result, output = _run_plain(_FakeBackend(), ":help\n:quit\n")
        for needle in (":speech", ":说", "STT", "语音实时回复", "角色自行决定", "外部服务", "不接麦克风"):
            self.assertIn(needle, output)


class OnboardingFlowTests(unittest.TestCase):
    """First render is a character/start wizard; Enter never starts by itself."""

    def _app(
        self,
        backend: _FakeBackend | None = None,
        *,
        character: str = "alice",
        initial_page: str | None = None,
    ) -> TuiApp:
        kwargs: dict = {}
        if initial_page is not None:
            kwargs["initial_page"] = initial_page
        app = TuiApp(
            backend=backend if backend is not None else _FakeBackend(),
            character_id=character,
            capabilities=TerminalCapabilities(True, True, True, 100, 30, ""),
            **kwargs,
        )
        app.refresh()
        return app

    def test_default_landing_is_character_wizard_with_next_steps(self) -> None:
        app = self._app()
        self.assertEqual(app.page, "characters")
        rendered = app.render_screen(plain=True)
        for needle in (
            "启动向导",
            "当前选中角色: alice（Alice）",
            "Enter 选中并弹出启动确认",
            "S / 输入 :start",
            "characters/<角色>/",
            "外部服务",
            "不会自动启动",
            "仅显示公开摘要与资源标记",
        ):
            self.assertIn(needle, rendered)

    def test_default_selection_matches_configured_character_and_is_marked(self) -> None:
        app = self._app(character="lerwa")
        self.assertEqual(app._selected, 1)
        plain = app.render_screen(plain=True)
        lerwa_row = next(
            line
            for line in plain.splitlines()
            if line.strip().startswith("|") and "lerwa" in line and "雪吱" in line
        )
        alice_row = next(
            line
            for line in plain.splitlines()
            if line.strip().startswith("|") and "alice" in line and "Alice" in line
        )
        self.assertIn(">", lerwa_row)
        self.assertNotIn(">", alice_row)
        self.assertIn("▶", app.render_screen())

    def test_enter_selects_then_confirms_then_starts_and_opens_runtime(self) -> None:
        backend = _FakeBackend()
        app = self._app(backend)
        app.handle_key("j")
        self.assertEqual(app._selected, 1)
        app.handle_key("ENTER")
        self.assertEqual(app.character_id, "lerwa")
        self.assertEqual(app.page, "characters")
        self.assertEqual(app._pending_confirm, "start")
        self.assertFalse(backend.started)
        self.assertIn("确认启动角色 lerwa", app._notice)
        self.assertIn("按 y 确认", app.render_screen(plain=True))
        app.handle_key("y")
        self.assertTrue(backend.started)
        self.assertEqual(backend.start_character, "lerwa")
        self.assertEqual(app.page, "runtime")
        rendered = app.render_screen(plain=True)
        self.assertIn("运行时", rendered)
        self.assertIn("已启动角色 lerwa", rendered)

    def test_cancel_after_enter_stays_on_characters_and_never_starts(self) -> None:
        backend = _FakeBackend()
        app = self._app(backend, character="lerwa")
        app.handle_key("ENTER")
        self.assertEqual(app._pending_confirm, "start")
        app.handle_key("n")
        self.assertFalse(backend.started)
        self.assertEqual(app.page, "characters")
        self.assertIn("已取消启动", app._notice)
        self.assertIn("角色页", app._notice)
        self.assertIn("已取消启动", app.render_screen(plain=True))
        self.assertEqual(app.character_id, "lerwa")

    def test_start_failure_shows_human_next_step_and_stays(self) -> None:
        backend = _FailingStartBackend("runtime is already running")
        app = self._app(backend)
        app.handle_key("ENTER")
        app.handle_key("y")
        self.assertEqual(app.page, "characters")
        self.assertIn("启动失败", app._notice)
        self.assertIn("下一步", app._notice)
        self.assertIn("已在运行", app._notice)
        self.assertIn("下一步", app.render_screen(plain=True))

    def test_start_failure_with_missing_cli_points_at_project_root(self) -> None:
        backend = _FailingStartBackend("cli.py not found under project root")
        app = self._app(backend)
        app.handle_key("s")
        self.assertEqual(app._pending_confirm, "start")
        app.handle_key("y")
        self.assertIn("项目根目录", app._notice)

    def test_run_tui_default_landing_is_characters(self) -> None:
        stdout = io.StringIO()
        result = run_tui(
            types.SimpleNamespace(character="alice"),
            backend=_FakeBackend(),
            stdin=io.StringIO(""),
            stdout=stdout,
            capabilities=TerminalCapabilities(True, True, True, 100, 30, ""),
            key_reader=_KeyReader(["q"]),
        )
        text = stdout.getvalue()
        self.assertEqual(result, 0)
        self.assertIn("启动向导", text)
        self.assertIn("[2:角色]", text)
        self.assertIn("1:仪表盘", text)

    def test_interactive_loop_enter_confirm_starts_and_opens_runtime(self) -> None:
        backend = _FakeBackend()
        stdout = io.StringIO()
        result = run_tui(
            types.SimpleNamespace(character="alice"),
            backend=backend,
            stdin=io.StringIO(""),
            stdout=stdout,
            capabilities=TerminalCapabilities(True, True, True, 100, 30, ""),
            key_reader=_KeyReader(["j", "ENTER", "y", "q"]),
        )
        self.assertEqual(result, 0)
        self.assertTrue(backend.started)
        self.assertEqual(backend.start_character, "lerwa")
        text = stdout.getvalue()
        self.assertIn("已启动角色 lerwa", text)
        self.assertIn("[3:运行时]", text)

    def test_plain_mode_shows_onboarding_and_start_commands(self) -> None:
        backend = _FakeBackend()
        result, output = _run_plain(backend, ":characters\n:select lerwa\n:start\ny\n:quit\n")
        self.assertEqual(result, 0)
        self.assertIn("启动向导: 当前角色 alice", output)
        for needle in (":characters", ":select", ":start", "tui> ", "启动向导"):
            self.assertIn(needle, output)
        self.assertTrue(backend.started)
        self.assertEqual(backend.start_character, "lerwa")
        self.assertIn("已启动角色 lerwa", output)

    def test_plain_letter_shortcuts_start_and_stop(self) -> None:
        backend = _FakeBackend()
        result, output = _run_plain(backend, "s\ny\nx\ny\nquit\n")
        self.assertEqual(result, 0)
        self.assertTrue(backend.started)
        self.assertTrue(backend.stopped)
        self.assertIn("确认 [y/N]", output)


class ConfigSetTests(unittest.TestCase):
    def test_set_previews_change_and_writes_only_after_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "config" / "04_tts.toml").write_text(
                "tts_volume = 1.25\n", encoding="utf-8"
            )
            hub = _services_hub(root)
            target = root / "config" / "99_tui_overrides.toml"

            _result, output = _run_plain(hub, ":set tts_volume 0.8\nn\n:quit\n")
            self.assertFalse(target.exists())
            self.assertIn("1.25", output)
            self.assertIn("0.8", output)
            self.assertIn("重启", output)

            result, output = _run_plain(hub, ":set tts_volume 0.8\ny\n:quit\n")
            self.assertEqual(result, 0)
            self.assertTrue(target.exists())
            written = target.read_text(encoding="utf-8")
            self.assertIn("tts_volume = 0.8", written)
            self.assertIn("已写入", output)
            self.assertIn("重启", output)
            self.assertNotIn("sk-", written)

    def test_set_rejects_secrets_urls_paths_and_control_characters(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "config" / "01_scene.toml").write_text(
                "[scene]\nlive_enabled = false\n", encoding="utf-8"
            )
            hub = _services_hub(root)
            target = root / "config" / "99_tui_overrides.toml"
            commands = (
                ':set llm_url "http://127.0.0.1:1"\n'
                ':set deepseek_api_key "sk-testvalue"\n'
                ':set user_name "../secret"\n'
                ':set user_name "C:/secret"\n'
                ':set user_name "bad\x01value"\n'
                ':set tool_calling.tools "not-an-array"\n'
                ":set scene.live_enabled maybe\n"
                ":set scene.live_enabled true\n"
                "n\n"
                ":quit\n"
            )
            result, output = _run_plain(hub, commands)
            self.assertEqual(result, 0)
            self.assertFalse(target.exists())
            self.assertIn("拒绝", output)
            self.assertIn("白名单", output)
            self.assertNotIn("sk-testvalue", output)

    def test_set_accepts_whitelisted_scene_switch(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config").mkdir()
            (root / "config" / "01_scene.toml").write_text(
                "[scene]\nlive_enabled = false\n", encoding="utf-8"
            )
            hub = _services_hub(root)
            result, output = _run_plain(
                hub, ":set scene.live_enabled true\ny\n:quit\n"
            )
            target = root / "config" / "99_tui_overrides.toml"
            self.assertEqual(result, 0)
            self.assertTrue(target.exists())
            self.assertIn("live_enabled = true", target.read_text(encoding="utf-8"))
            self.assertIn("已写入", output)


class ToolEnablementTests(unittest.TestCase):
    class _Tool:
        def __init__(self, name: str, actions: list[str], default_enabled: bool) -> None:
            self.name = name
            self.actions = actions
            self.default_enabled = default_enabled
            self.description = "tool"

        def as_dict(self) -> dict:
            return {
                "name": self.name,
                "actions": self.actions,
                "default_enabled": self.default_enabled,
                "description": self.description,
            }

    class _Config:
        def __init__(self, values: dict) -> None:
            self.values = values

        def snapshot(self) -> dict:
            return {"values": self.values}

    class _Catalog:
        def __init__(self, tools: list) -> None:
            self.tools = tools

        def catalog(self) -> list:
            return self.tools

    def _render_tools(self, values: dict) -> str:
        tools = [
            self._Tool("search_memory", ["search_memory"], False),
            self._Tool("say", ["say"], True),
        ]
        hub = types.SimpleNamespace(config=self._Config(values), tools=self._Catalog(tools))
        app = TuiApp(
            backend=ServicesBackend(hub),
            capabilities=TerminalCapabilities(False, False, True, 100, 30, "plain"),
        )
        app.set_page("tools")
        return app.render_screen(plain=True)

    def test_configured_enablement_is_shown_as_enabled_or_disabled(self) -> None:
        rendered = self._render_tools({"tool_calling": {"tools": ["search_memory"]}})
        self.assertIn("已启用", rendered)
        self.assertIn("未启用", rendered)

    def test_missing_tool_config_is_unknown_not_disabled(self) -> None:
        rendered = self._render_tools({})
        self.assertIn("默认启用", rendered)
        self.assertNotIn("未启用", rendered)


if __name__ == "__main__":
    unittest.main()
