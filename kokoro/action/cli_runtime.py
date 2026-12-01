#!/usr/bin/env python3
"""CLI runtime dispatcher."""

from __future__ import annotations

import sys
import time
import traceback

from kokoro.action.cli_common import CONFIG, _install_cli_log, configure_debug_run, get_args


TUI_NON_TTY_MESSAGE = (
    "[tui] Interactive terminal required; use --output-mode text for piped or scripted runs."
)


def _is_interactive_terminal() -> bool:
    for stream in (sys.stdin, sys.stdout):
        try:
            if not stream.isatty():
                return False
        except (AttributeError, ValueError):
            return False
    return True


def run_tui_mode(args) -> None:
    """Hand the shared argparse namespace to the TUI frontend (kokoro.tui.app).

    ``--tui-plain`` is the explicit opt-in for scripted or piped runs; without
    it a non-TTY process keeps the quick-exit message instead of launching.
    """
    plain = bool(getattr(args, "tui_plain", False))
    if not plain and not _is_interactive_terminal():
        print(TUI_NON_TTY_MESSAGE, file=sys.stderr)
        return
    try:
        from kokoro.tui.app import run_tui
    except ImportError as exc:
        print(f"[tui] TUI frontend unavailable: {exc}", file=sys.stderr)
        return
    run_tui(args)


def main(args=None) -> None:
    if args is None:
        args = get_args()
    if args.output_mode == "tui":
        run_tui_mode(args)
        return
    configure_debug_run(args, CONFIG)
    if args.list_devices:
        from kokoro.action.tools.speech_input import stt as stt_mod

        stt_mod.list_devices()
        return
    if args.output_mode == "text":
        import text_cli

        text_cli.main(args)
        return
    if args.output_mode == "life-debug":
        from scripts import run_life_runtime_debug

        raise SystemExit(run_life_runtime_debug.main(args))
    if args.multi:
        from kokoro.action import multi_cli_runtime

        multi_cli_runtime.run(args)
        return
    from kokoro.action import single_cli_runtime

    single_cli_runtime.run(args)


def _run_tui_entry(args) -> None:
    """Enter the TUI without the console tee log or debug-run bookkeeping.

    The TUI owns its terminal: page output (including ANSI control codes)
    must never be copied into ``logs/cli-*.log``, and starting the frontend
    must not touch debug configuration or initialize devices/services.
    """
    try:
        main(args)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"\n[error] {type(exc).__name__}: {exc}", file=sys.stderr)


def run() -> None:
    args = get_args()
    if args.output_mode == "tui":
        _run_tui_entry(args)
        return
    _cli_log, _stdout, _stderr = _install_cli_log()
    try:
        main(args)
    except KeyboardInterrupt:
        print("\n\nBye.")
    except Exception as exc:
        print(f"\n[error] {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        time.sleep(0.3)
        sys.stdout = _stdout
        sys.stderr = _stderr
        _cli_log.close()


if __name__ == "__main__":
    run()
