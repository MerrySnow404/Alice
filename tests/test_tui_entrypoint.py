"""Unified CLI entry: TUI output mode, dispatch, and non-TTY quick exit.

The TUI frontend lives in ``kokoro.tui.app`` and is imported only on demand.
These tests guard the entry-point contract without starting Qt, audio devices,
or the LifeRuntime: dispatch tests fake ``run_tui`` and terminal detection is
driven by fake streams.  The subprocess tests exercise the real ``cli.py``
entry with piped stdin, and must not echo page content into their reports.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from kokoro.action import cli_common, cli_runtime


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def _parse(argv: list[str]) -> argparse.Namespace:
    with mock.patch.object(sys, "argv", ["cli.py", *argv]):
        return cli_common.get_args()


def _tui_args(**overrides) -> argparse.Namespace:
    values = {
        "output_mode": "tui",
        "list_devices": False,
        "multi": None,
        "debug_run": False,
        "debug_run_dir": "",
        "character": "alice",
        "tui_plain": False,
        "tui_page": "",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class _TuiStub:
    def __init__(self) -> None:
        self.calls: list[argparse.Namespace] = []

    def run_tui(self, args: argparse.Namespace | None = None) -> None:
        self.calls.append(args)


def _install_tui_stub(stub: _TuiStub):
    package = types.ModuleType("kokoro.tui")
    app = types.ModuleType("kokoro.tui.app")
    app.run_tui = stub.run_tui
    package.app = app
    return mock.patch.dict(
        sys.modules,
        {"kokoro.tui": package, "kokoro.tui.app": app},
    )


class TuiArgumentTests(unittest.TestCase):
    def test_output_mode_accepts_tui(self) -> None:
        args = _parse(["--output-mode", "tui"])
        self.assertEqual(args.output_mode, "tui")
        self.assertFalse(args.tui)
        self.assertFalse(args.tui_plain)
        self.assertEqual(args.tui_page, "")

    def test_tui_shortcut_sets_output_mode(self) -> None:
        args = _parse(["--tui"])
        self.assertEqual(args.output_mode, "tui")

    def test_tui_plain_flag_implies_tui_mode(self) -> None:
        args = _parse(["--tui-plain"])
        self.assertEqual(args.output_mode, "tui")
        self.assertTrue(args.tui_plain)

    def test_tui_page_flag_selects_initial_page(self) -> None:
        args = _parse(["--tui", "--tui-page", "runtime"])
        self.assertEqual(args.output_mode, "tui")
        self.assertEqual(args.tui_page, "runtime")

    def test_unknown_tui_page_is_rejected(self) -> None:
        stderr = io.StringIO()
        with mock.patch.object(
            sys, "argv", ["cli.py", "--tui", "--tui-page", "nope"]
        ), mock.patch.object(sys, "stderr", stderr):
            with self.assertRaises(SystemExit) as raised:
                cli_common.get_args()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())

    def test_help_lists_tui_mode_shortcut_and_plain_flags(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(sys, "argv", ["cli.py", "--help"]), mock.patch.object(
            sys, "stdout", stdout
        ):
            with self.assertRaises(SystemExit) as raised:
                cli_common.get_args()
        self.assertEqual(raised.exception.code, 0)
        help_text = stdout.getvalue()
        self.assertIn("tui", help_text)
        self.assertIn("--tui", help_text)
        self.assertIn("--tui-plain", help_text)
        self.assertIn("--tui-page", help_text)

    def test_unknown_output_mode_is_rejected(self) -> None:
        stderr = io.StringIO()
        with mock.patch.object(sys, "argv", ["cli.py", "--output-mode", "gui"]), mock.patch.object(
            sys, "stderr", stderr
        ):
            with self.assertRaises(SystemExit) as raised:
                cli_common.get_args()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("invalid choice", stderr.getvalue())


class TerminalDetectionTests(unittest.TestCase):
    def test_both_streams_must_be_a_tty(self) -> None:
        with mock.patch.object(sys, "stdin", _Stream(True)), mock.patch.object(
            sys, "stdout", _Stream(True)
        ):
            self.assertTrue(cli_runtime._is_interactive_terminal())
        with mock.patch.object(sys, "stdin", _Stream(True)), mock.patch.object(
            sys, "stdout", _Stream(False)
        ):
            self.assertFalse(cli_runtime._is_interactive_terminal())
        with mock.patch.object(sys, "stdin", _Stream(False)), mock.patch.object(
            sys, "stdout", _Stream(True)
        ):
            self.assertFalse(cli_runtime._is_interactive_terminal())

    def test_stream_without_isatty_is_not_interactive(self) -> None:
        with mock.patch.object(sys, "stdin", object()), mock.patch.object(
            sys, "stdout", _Stream(True)
        ):
            self.assertFalse(cli_runtime._is_interactive_terminal())

    def test_stream_with_broken_isatty_is_not_interactive(self) -> None:
        class _BrokenStream:
            def isatty(self) -> bool:
                raise ValueError("I/O operation on closed file")

        with mock.patch.object(sys, "stdin", _BrokenStream()), mock.patch.object(
            sys, "stdout", _Stream(True)
        ):
            self.assertFalse(cli_runtime._is_interactive_terminal())


class TuiDispatchTests(unittest.TestCase):
    def test_non_tty_exits_quickly_without_launching_tui(self) -> None:
        stub = _TuiStub()
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules), mock.patch.object(
            cli_runtime, "get_args", return_value=_tui_args()
        ), mock.patch.object(sys, "stdin", _Stream(False)), mock.patch.object(
            sys, "stdout", _Stream(False)
        ), mock.patch.object(sys, "stderr", stderr), _install_tui_stub(stub):
            sys.modules.pop("kokoro.tui", None)
            sys.modules.pop("kokoro.tui.app", None)
            cli_runtime.main()
            self.assertNotIn("kokoro.tui", sys.modules)
        self.assertEqual(stub.calls, [])
        self.assertIn("Interactive terminal required", stderr.getvalue())

    def test_non_tty_with_tui_plain_launches_tui(self) -> None:
        stub = _TuiStub()
        args = _tui_args(tui_plain=True)
        with mock.patch.object(
            cli_runtime, "get_args", return_value=args
        ), mock.patch.object(sys, "stdin", _Stream(False)), mock.patch.object(
            sys, "stdout", _Stream(False)
        ), _install_tui_stub(stub):
            cli_runtime.main()
        self.assertEqual(stub.calls, [args])

    def test_tty_launches_tui_with_parsed_args(self) -> None:
        stub = _TuiStub()
        args = _tui_args()
        with mock.patch.object(
            cli_runtime, "get_args", return_value=args
        ), mock.patch.object(sys, "stdin", _Stream(True)), mock.patch.object(
            sys, "stdout", _Stream(True)
        ), _install_tui_stub(stub):
            cli_runtime.main()
        self.assertEqual(stub.calls, [args])

    def test_tui_dispatches_before_multi_mode(self) -> None:
        stub = _TuiStub()
        args = _tui_args(multi="alice,penglai")
        with mock.patch.object(
            cli_runtime, "get_args", return_value=args
        ), mock.patch.object(sys, "stdin", _Stream(True)), mock.patch.object(
            sys, "stdout", _Stream(True)
        ), mock.patch(
            "kokoro.action.multi_cli_runtime.run",
            side_effect=AssertionError("multi mode must not run in TUI mode"),
        ), _install_tui_stub(stub):
            cli_runtime.main()
        self.assertEqual(stub.calls, [args])

    def test_missing_tui_module_reports_and_returns(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(sys.modules), mock.patch.object(
            cli_runtime, "get_args", return_value=_tui_args()
        ), mock.patch.object(sys, "stdin", _Stream(True)), mock.patch.object(
            sys, "stdout", _Stream(True)
        ), mock.patch.object(sys, "stderr", stderr):
            sys.modules["kokoro.tui"] = None
            sys.modules.pop("kokoro.tui.app", None)
            cli_runtime.main()
        self.assertIn("TUI frontend unavailable", stderr.getvalue())


class TuiEntrypointIsolationTests(unittest.TestCase):
    """TUI must not install the console tee log or touch debug-run config."""

    def test_tui_run_skips_tee_log_and_debug_config(self) -> None:
        stub = _TuiStub()
        args = _tui_args()
        with mock.patch.object(
            cli_runtime, "get_args", return_value=args
        ), mock.patch.object(
            cli_runtime,
            "_install_cli_log",
            side_effect=AssertionError("TUI must not install TeeStream logging"),
        ), mock.patch.object(
            cli_runtime,
            "configure_debug_run",
            side_effect=AssertionError("TUI must not configure debug runs"),
        ), mock.patch.object(sys, "stdin", _Stream(True)), mock.patch.object(
            sys, "stdout", _Stream(True)
        ), _install_tui_stub(stub):
            cli_runtime.run()
        self.assertEqual(stub.calls, [args])

    def test_non_tui_run_still_installs_tee_log_and_main(self) -> None:
        args = _tui_args(output_mode="text")
        layout = _Stream(True)
        logfile = mock.Mock()
        with mock.patch.object(
            cli_runtime, "get_args", return_value=args
        ), mock.patch.object(
            cli_runtime, "_install_cli_log", return_value=(logfile, layout, layout)
        ) as install_log, mock.patch.object(
            cli_runtime, "main"
        ) as main_mock, mock.patch.object(
            cli_runtime.time, "sleep"
        ), mock.patch.object(sys, "stdout", layout), mock.patch.object(
            sys, "stderr", layout
        ):
            cli_runtime.run()
        install_log.assert_called_once_with()
        main_mock.assert_called_once_with(args)
        logfile.close.assert_called_once_with()


def _cli_log_names() -> set[str]:
    log_dir = PROJECT_ROOT / "logs"
    if not log_dir.is_dir():
        return set()
    return {path.name for path in log_dir.glob("cli-*.log")}


def _tui_markers_in_new_cli_logs(before: set[str]) -> set[str]:
    """Names of new cli logs that contain this run's TUI output.

    Only new files are inspected so unrelated concurrent runs in a shared
    workspace cannot make the assertion fail; file contents are never
    reported, only names of offenders.
    """

    log_dir = PROJECT_ROOT / "logs"
    markers = ("tui> ", "页面: 1 仪表盘", "Interactive terminal required")
    offenders: set[str] = set()
    if not log_dir.is_dir():
        return offenders
    for path in log_dir.glob("cli-*.log"):
        if path.name in before:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if any(marker in text for marker in markers):
            offenders.add(path.name)
    return offenders


def _run_cli(*argv: str, stdin_text: str = "") -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PYTHONUTF8", "1")
    env["COLUMNS"] = "100"
    env["LINES"] = "30"
    return subprocess.run(
        [sys.executable, "cli.py", *argv],
        cwd=str(PROJECT_ROOT),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=180,
    )


class TuiPlainSubprocessTests(unittest.TestCase):
    """Real ``python cli.py --tui --tui-plain`` runs driven by piped stdin."""

    def test_plain_pipe_enters_app_switches_page_and_leaves_no_log(self) -> None:
        logs_before = _cli_log_names()
        proc = _run_cli(
            "--tui",
            "--tui-plain",
            "-c",
            "alice",
            stdin_text="help\n2\nquit\n",
        )
        self.assertEqual(proc.returncode, 0, f"cli.py exited {proc.returncode}")
        self.assertNotIn("Interactive terminal required", proc.stderr)
        # Entered the line-mode app: prompt plus plain (ANSI-free) rendering.
        self.assertIn("tui> ", proc.stdout)
        self.assertNotIn("\x1b[", proc.stdout)
        # :help rendered the command page, then the characters page opened.
        self.assertIn("页面: 1 仪表盘", proc.stdout)
        self.assertIn("仅显示公开摘要与资源标记", proc.stdout)
        # No console tee log, no debug-run bookkeeping, no runtime launch.
        self.assertNotIn("[cli] Log file:", proc.stdout + proc.stderr)
        self.assertNotIn("[debug-run]", proc.stdout + proc.stderr)
        self.assertEqual(_tui_markers_in_new_cli_logs(logs_before), set())

    def test_non_tty_without_plain_keeps_message_and_writes_no_log(self) -> None:
        logs_before = _cli_log_names()
        proc = _run_cli("--tui", stdin_text="help\nquit\n")
        self.assertEqual(proc.returncode, 0, f"cli.py exited {proc.returncode}")
        self.assertIn("Interactive terminal required", proc.stderr)
        self.assertNotIn("tui> ", proc.stdout)
        self.assertNotIn("[cli] Log file:", proc.stdout + proc.stderr)
        self.assertEqual(_tui_markers_in_new_cli_logs(logs_before), set())


def _tui_app_available() -> bool:
    try:
        if importlib.util.find_spec("kokoro.tui") is None:
            return False
        return importlib.util.find_spec("kokoro.tui.app") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


class TuiImportIsolationTests(unittest.TestCase):
    def test_cli_runtime_keeps_heavy_frontends_lazy(self) -> None:
        forbidden = (
            "kokoro.tui",
            "sounddevice",
            "sherpa_onnx",
            "PySide6",
            "PyQt5",
            "PyQt6",
            "textual",
            "prompt_toolkit",
        )
        code = (
            "import sys\n"
            "import kokoro.action.cli_runtime\n"
            f"heavy = [name for name in {forbidden!r} if name in sys.modules]\n"
            "print(','.join(heavy))\n"
            "raise SystemExit(1 if heavy else 0)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    @unittest.skipUnless(
        _tui_app_available(),
        "kokoro.tui.app is not available in this checkout",
    )
    def test_importing_tui_app_does_not_load_qt_or_audio(self) -> None:
        forbidden = (
            "PySide6",
            "PyQt5",
            "PyQt6",
            "sounddevice",
            "pyaudio",
            "sherpa_onnx",
            "textual",
            "prompt_toolkit",
        )
        code = (
            "import sys\n"
            "import kokoro.tui.app\n"
            f"loaded = [name for name in {forbidden!r} if name in sys.modules]\n"
            "print(','.join(loaded))\n"
            "raise SystemExit(1 if loaded else 0)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
