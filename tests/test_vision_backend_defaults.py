"""Vision routing defaults, explicit overrides, and QQ single-route behaviour.

No network access: requests are mocked and only synthetic image bytes are used.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from kokoro.action.tools.observe_screen.vision_config import (
    BACKENDS,
    BACKEND_DASHSCOPE,
    BACKEND_OLLAMA,
    BACKEND_OPENCODE,
    DEFAULT_BACKEND,
    resolve_vision_backend,
    resolve_vision_model,
    resolve_vision_route,
)

_ROOT = Path(__file__).resolve().parents[1]
_IMAGE_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
_PROXY_URL = "http://127.0.0.1:18778/zen/go/v1"
_SECRET = "sk-test-secret-do-not-leak"
_LLM_MODEL = "deepseek-v4.1-flash"


def _patch_config(conf: dict | None = None, llm_model: str = _LLM_MODEL):
    """Patch the config accessors used while resolving a vision route."""
    return (
        mock.patch("kokoro.core.config.load", return_value=dict(conf or {})),
        mock.patch("kokoro.core.config.llm_model", return_value=llm_model),
    )


class _FakeResponse:
    def __init__(self, payload: dict | None = None, *, status_code: int = 200) -> None:
        self._payload = payload or {}
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.text = ""

    def json(self) -> dict:
        return self._payload


def _synthetic_png(path: Path) -> None:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"synthetic-vision-test")


class GlobalDefaultResolutionTests(unittest.TestCase):
    def test_default_backend_is_opencode(self) -> None:
        self.assertEqual(DEFAULT_BACKEND, BACKEND_OPENCODE)
        load_patch, llm_patch = _patch_config()
        with load_patch, llm_patch:
            self.assertEqual(resolve_vision_backend(), BACKEND_OPENCODE)
            self.assertEqual(resolve_vision_backend(None), BACKEND_OPENCODE)
            self.assertEqual(resolve_vision_backend("  "), BACKEND_OPENCODE)

    def test_default_model_is_llm_model(self) -> None:
        for llm in ("deepseek-v4.1-flash", "deepseek-v4.1-pro"):
            load_patch, llm_patch = _patch_config({}, llm_model=llm)
            with load_patch, llm_patch:
                self.assertEqual(resolve_vision_route(), (BACKEND_OPENCODE, llm))
                self.assertEqual(resolve_vision_model(BACKEND_OPENCODE, None), llm)

    def test_default_config_file_switches_to_opencode(self) -> None:
        config = tomllib.loads(
            (_ROOT / "config" / "12_vision_context.toml").read_text(encoding="utf-8")
        )
        self.assertEqual(config["vision_backend"], "opencode")
        self.assertEqual(config["vision_opencode_model"], "")
        # vision_model stays the dashscope/ollama default, unused by opencode.
        self.assertEqual(config["vision_model"], "qwen-vl-plus")

    def test_analyze_image_without_arguments_uses_opencode(self) -> None:
        from kokoro.action.tools.observe_screen.vision_public import analyze_image

        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(url=url, payload=json, headers=headers)
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }
            )

        load_patch, llm_patch = _patch_config({})
        with load_patch, llm_patch, \
                mock.patch("kokoro.core.config.deepseek_url", return_value=_PROXY_URL), \
                mock.patch("kokoro.core.config.deepseek_api_key", return_value=_SECRET), \
                mock.patch("requests.post", side_effect=fake_post), \
                mock.patch("kokoro.core.token_usage.record_usage"):
            text = analyze_image(_IMAGE_URI, "看图", timeout=20)

        self.assertEqual(text, "ok")
        self.assertEqual(captured["url"], _PROXY_URL + "/chat/completions")
        self.assertEqual(captured["payload"]["model"], _LLM_MODEL)
        self.assertEqual(captured["headers"]["Authorization"], f"Bearer {_SECRET}")


class ExplicitOverrideTests(unittest.TestCase):
    def test_dashscope_remains_selectable(self) -> None:
        load_patch, llm_patch = _patch_config({})
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_DASHSCOPE), (BACKEND_DASHSCOPE, "qwen-vl-plus")
            )

        load_patch, llm_patch = _patch_config({"vision_model": "qwen-vl-max"})
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_DASHSCOPE), (BACKEND_DASHSCOPE, "qwen-vl-max")
            )

    def test_ollama_remains_selectable(self) -> None:
        load_patch, llm_patch = _patch_config({})
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_OLLAMA), (BACKEND_OLLAMA, "qwen2.5vl:3b")
            )

        # The shipped vision_model belongs to DashScope; ollama must not use it.
        load_patch, llm_patch = _patch_config({"vision_model": "qwen-vl-plus"})
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_OLLAMA), (BACKEND_OLLAMA, "qwen2.5vl:3b")
            )

        load_patch, llm_patch = _patch_config({"vision_model": "llava"})
        with load_patch, llm_patch:
            self.assertEqual(resolve_vision_route(BACKEND_OLLAMA), (BACKEND_OLLAMA, "llava"))

    def test_dashscope_ignores_ollama_default_model(self) -> None:
        load_patch, llm_patch = _patch_config({"vision_model": "qwen2.5vl:3b"})
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_DASHSCOPE), (BACKEND_DASHSCOPE, "qwen-vl-plus")
            )

    def test_explicit_model_wins_for_dashscope(self) -> None:
        load_patch, llm_patch = _patch_config({"vision_model": "qwen-vl-plus"})
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_DASHSCOPE, "qwen-vl-max"),
                (BACKEND_DASHSCOPE, "qwen-vl-max"),
            )

    def test_opencode_route_override_wins_over_llm_model(self) -> None:
        load_patch, llm_patch = _patch_config(
            {"vision_model": "qwen-vl-plus", "vision_opencode_model": "deepseek-v4.1-pro"}
        )
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_OPENCODE),
                (BACKEND_OPENCODE, "deepseek-v4.1-pro"),
            )
            self.assertEqual(
                resolve_vision_route(None, "qwen-vl-plus"),
                (BACKEND_OPENCODE, "deepseek-v4.1-pro"),
            )

    def test_explicit_model_wins_over_opencode_route_override(self) -> None:
        load_patch, llm_patch = _patch_config(
            {"vision_opencode_model": "deepseek-v4.1-pro"}
        )
        with load_patch, llm_patch:
            self.assertEqual(
                resolve_vision_route(BACKEND_OPENCODE, "deepseek-v4.1-flash"),
                (BACKEND_OPENCODE, "deepseek-v4.1-flash"),
            )

    def test_route_resolution_is_idempotent(self) -> None:
        """``_vision_result`` resolves again; a resolved pair must not drift."""
        cases = [
            ({}, {}, "deepseek-v4.1-flash"),
            ({"vision_opencode_model": "deepseek-v4.1-pro"}, {}, "deepseek-v4.1-flash"),
            ({"vision_model": "qwen-vl-max"}, {"backend": "dashscope"}, "deepseek-v4.1-flash"),
            ({"vision_model": "llava"}, {"backend": "ollama"}, "deepseek-v4.1-flash"),
        ]
        for conf, kwargs, llm in cases:
            load_patch, llm_patch = _patch_config(conf, llm_model=llm)
            with load_patch, llm_patch:
                once = resolve_vision_route(**kwargs)
                twice = resolve_vision_route(*once)
            self.assertEqual(once, twice)

    def test_unknown_backend_is_rejected(self) -> None:
        load_patch, llm_patch = _patch_config({})
        with load_patch, llm_patch:
            with self.assertRaises(ValueError):
                resolve_vision_route("openrouter")

    def test_backend_list_covers_all_routes(self) -> None:
        self.assertEqual(
            set(BACKENDS), {BACKEND_OPENCODE, BACKEND_DASHSCOPE, BACKEND_OLLAMA}
        )


class QQRouteConsistencyTests(unittest.TestCase):
    """Understanding and sticker-save must stay on the route that read the image."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.image_path = Path(self._tmp.name) / "synthetic.png"
        _synthetic_png(self.image_path)

    def _understanding(self, *, backend=None, model=None, conf=None):
        from kokoro.action.tools.qq import media_vision

        calls: list[dict] = []

        def fake_analyze(*args, **kwargs):
            calls.append(dict(kwargs))
            return json.dumps(
                {
                    "kind": "sticker",
                    "description": "一张合成测试图",
                    "text": "SYNTH",
                    "tone": "轻松",
                    "context_meaning": "测试用",
                }
            )

        load_patch, llm_patch = _patch_config(
            conf if conf is not None else {"vision_backend": "opencode", "vision_model": "qwen-vl-plus"}
        )
        with load_patch, llm_patch, \
                mock.patch("kokoro.action.tools.observe_screen.analyze_image", side_effect=fake_analyze):
            understood = media_vision.understand_image(
                mock.Mock(summary="", file="x.png"),
                str(self.image_path),
                sender="tester",
                context_lines=["hi"],
                timeout=10,
                model=model,
                backend=backend,
            )
        return understood, calls

    def _save_decision(self, understood, conf):
        from kokoro.action.tools.qq import media_vision

        calls: list[dict] = []

        def fake_analyze(*args, **kwargs):
            calls.append(dict(kwargs))
            return json.dumps({"save": True, "reason": "合成测试", "desc": "测试图"})

        load_patch, llm_patch = _patch_config(conf)
        with load_patch, llm_patch, \
                mock.patch("kokoro.action.tools.observe_screen.analyze_image", side_effect=fake_analyze):
            decision = media_vision.decide_save_sticker(
                understood, inner_stream="", candidates=""
            )
        return decision, calls

    def test_understanding_records_resolved_route(self) -> None:
        understood, calls = self._understanding()
        self.assertEqual(understood.vision_backend, BACKEND_OPENCODE)
        self.assertEqual(understood.vision_model, _LLM_MODEL)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["backend"], BACKEND_OPENCODE)
        self.assertEqual(calls[0]["model"], _LLM_MODEL)
        self.assertEqual(calls[0]["function"], "qq_image_understand")

    def test_sticker_decision_reuses_route_when_config_changes(self) -> None:
        understood, _ = self._understanding()
        decision, calls = self._save_decision(
            understood,
            {"vision_backend": "dashscope", "vision_model": "qwen-vl-max"},
        )

        self.assertTrue(decision.get("save"))
        self.assertEqual(calls[0]["backend"], understood.vision_backend)
        self.assertEqual(calls[0]["model"], understood.vision_model)
        self.assertEqual(calls[0]["function"], "qq_sticker_save_decision")

    def test_explicit_qq_route_is_kept_for_both_calls(self) -> None:
        understood, calls = self._understanding(backend="ollama", model="llava")
        self.assertEqual(understood.vision_backend, BACKEND_OLLAMA)
        self.assertEqual(understood.vision_model, "llava")
        self.assertEqual(calls[0]["model"], "llava")

        _, save_calls = self._save_decision(
            understood, {"vision_backend": "dashscope", "vision_model": "qwen-vl-plus"}
        )
        self.assertEqual(save_calls[0]["backend"], BACKEND_OLLAMA)
        self.assertEqual(save_calls[0]["model"], "llava")

    def test_qq_opencode_route_override_is_shared(self) -> None:
        understood, _ = self._understanding(
            conf={
                "vision_backend": "opencode",
                "vision_model": "qwen-vl-plus",
                "vision_opencode_model": "deepseek-v4.1-pro",
            }
        )
        self.assertEqual(understood.vision_model, "deepseek-v4.1-pro")
        _, save_calls = self._save_decision(understood, {"vision_backend": "opencode"})
        self.assertEqual(save_calls[0]["model"], "deepseek-v4.1-pro")


class VisionCliOptionTests(unittest.TestCase):
    def test_cli_accepts_every_backend(self) -> None:
        from kokoro.action.tools.observe_screen.vision_cli import build_parser

        parser = build_parser()
        action = next(a for a in parser._actions if a.dest == "backend")
        self.assertEqual(set(action.choices), set(BACKENDS))
        self.assertIsNone(action.default)

        for backend in BACKENDS:
            args = parser.parse_args(["--backend", backend, "--model", "m"])
            self.assertEqual(args.backend, backend)
            self.assertEqual(args.model, "m")

    def test_cli_rejects_unknown_backend(self) -> None:
        from kokoro.action.tools.observe_screen.vision_cli import build_parser

        parser = build_parser()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["--backend", "openrouter"])


if __name__ == "__main__":
    unittest.main()
