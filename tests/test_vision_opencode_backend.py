"""Unit tests for the opencode vision backend (no real network calls)."""

from __future__ import annotations

import unittest
from unittest import mock

from kokoro.action.tools.observe_screen.vision_backend import _call_opencode, _vision_result
from kokoro.action.tools.observe_screen.vision_config import (
    DASHSCOPE_URL,
    opencode_chat_url,
    resolve_opencode_model,
)

_IMAGE_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
_PROXY_URL = "http://127.0.0.1:18778/zen/go/v1"
_SECRET = "sk-test-secret-do-not-leak"


class _FakeResponse:
    def __init__(self, payload: dict | None = None, *, status_code: int = 200, text: str = "") -> None:
        self._payload = payload or {}
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.text = text

    def json(self) -> dict:
        return self._payload


def _config_patch(**overrides):
    conf = {"vision_model": "qwen-vl-plus", "vision_opencode_model": ""}
    conf.update(overrides)
    return mock.patch("kokoro.core.config.load", return_value=conf)


def _opencode_env():
    """Patch the config accessors used by the opencode route."""
    return (
        mock.patch("kokoro.core.config.deepseek_url", return_value=_PROXY_URL),
        mock.patch("kokoro.core.config.deepseek_api_key", return_value=_SECRET),
        mock.patch("kokoro.core.config.llm_model", return_value="deepseek-v4.1-flash"),
    )


class OpencodeUrlTests(unittest.TestCase):
    def test_appends_v1_when_base_has_no_version(self) -> None:
        self.assertEqual(
            opencode_chat_url("http://127.0.0.1:18778/zen/go"),
            "http://127.0.0.1:18778/zen/go/v1/chat/completions",
        )

    def test_does_not_duplicate_v1_suffix(self) -> None:
        self.assertEqual(
            opencode_chat_url(_PROXY_URL + "/"),
            _PROXY_URL + "/chat/completions",
        )

    def test_empty_base_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            opencode_chat_url("  ")


class OpencodeModelResolutionTests(unittest.TestCase):
    def test_explicit_config_override_wins(self) -> None:
        with _config_patch(vision_opencode_model="deepseek-v4.1-pro"):
            with mock.patch("kokoro.core.config.llm_model", return_value="deepseek-v4.1-flash"):
                self.assertEqual(resolve_opencode_model("qwen-vl-plus"), "deepseek-v4.1-pro")

    def test_placeholder_models_fall_back_to_llm_model(self) -> None:
        for passed in ("qwen-vl-plus", "qwen-vl-max", "qwen2.5vl:3b", "", None):
            with _config_patch():
                with mock.patch("kokoro.core.config.llm_model", return_value="deepseek-v4.1-flash"):
                    self.assertEqual(resolve_opencode_model(passed), "deepseek-v4.1-flash")

    def test_explicit_per_call_model_is_kept(self) -> None:
        with _config_patch(vision_model="qwen-vl-plus"):
            with mock.patch("kokoro.core.config.llm_model", return_value="deepseek-v4.1-flash"):
                self.assertEqual(
                    resolve_opencode_model("deepseek-v4.1-pro"), "deepseek-v4.1-pro"
                )


class OpencodeRequestTests(unittest.TestCase):
    def test_request_url_payload_and_image_parts(self) -> None:
        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(url=url, payload=json, headers=headers, timeout=timeout)
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": "屏幕上是编辑器"}}],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 18},
                }
            )

        env = _opencode_env()
        with _config_patch(), env[0], env[1], env[2]:
            with mock.patch("requests.post", side_effect=fake_post):
                with mock.patch("kokoro.core.token_usage.record_usage") as rec:
                    text = _vision_result(
                        [(_IMAGE_URI, "看看这个")],
                        model="qwen-vl-plus",
                        backend="opencode",
                        base_url=None,
                        api_key=None,
                        timeout=30,
                        function="qq_image_understand",
                    )

        self.assertEqual(text, "屏幕上是编辑器")
        self.assertEqual(captured["url"], _PROXY_URL + "/chat/completions")
        payload = captured["payload"]
        self.assertEqual(payload["model"], "deepseek-v4.1-flash")
        self.assertEqual(payload["stream"], False)
        parts = payload["messages"][0]["content"]
        self.assertEqual(parts[0], {"type": "text", "text": "看看这个"})
        self.assertEqual(parts[1], {"type": "image_url", "image_url": {"url": _IMAGE_URI}})
        self.assertIsInstance(parts[1]["image_url"], dict)
        self.assertIsInstance(payload["messages"][0]["content"], list)
        self.assertEqual(captured["headers"]["Authorization"], f"Bearer {_SECRET}")
        rec.assert_called_once_with(
            "deepseek-v4.1-flash",
            "qq_image_understand",
            {"prompt_tokens": 1200, "completion_tokens": 18},
        )

    def test_model_override_reaches_payload(self) -> None:
        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(payload=json)
            return _FakeResponse({"choices": [{"message": {"content": "ok"}}]})

        env = _opencode_env()
        with _config_patch(), env[0], env[1], env[2]:
            with mock.patch("requests.post", side_effect=fake_post):
                _vision_result(
                    [(_IMAGE_URI, "p")], "qwen-vl-plus", "opencode", None, None, 30
                )
        self.assertEqual(captured["payload"]["model"], "deepseek-v4.1-flash")

        captured.clear()
        with _config_patch(vision_opencode_model="deepseek-v4.1-pro"), env[0], env[1], env[2]:
            with mock.patch("requests.post", side_effect=fake_post):
                _vision_result(
                    [(_IMAGE_URI, "p")], "qwen-vl-plus", "opencode", None, None, 30
                )
        self.assertEqual(captured["payload"]["model"], "deepseek-v4.1-pro")

    def test_content_part_list_response_is_joined(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "左边"},
                            {"type": "text", "text": "是窗口"},
                        ]
                    }
                }
            ]
        }

        def fake_post(*args, **kwargs):
            return _FakeResponse(payload)

        with mock.patch("requests.post", side_effect=fake_post):
            with mock.patch("kokoro.core.token_usage.record_usage"):
                text = _call_opencode(
                    [(_IMAGE_URI, "p")], "deepseek-v4.1-flash", _PROXY_URL, None, 10
                )
        self.assertEqual(text, "左边是窗口")

    def test_error_message_does_not_leak_api_key(self) -> None:
        def fake_post(*args, **kwargs):
            return _FakeResponse(
                status_code=401,
                text=f"invalid api key: {_SECRET}",
            )

        with mock.patch("requests.post", side_effect=fake_post):
            with self.assertRaises(RuntimeError) as ctx:
                _call_opencode(
                    [(_IMAGE_URI, "p")], "deepseek-v4.1-flash", _PROXY_URL, _SECRET, 10
                )

        message = str(ctx.exception)
        self.assertNotIn(_SECRET, message)
        self.assertIn("***", message)
        self.assertIn("401", message)

    def test_http_200_error_payload_raises_without_key(self) -> None:
        def fake_post(*args, **kwargs):
            return _FakeResponse(
                {"error": {"message": f"upstream auth failed for {_SECRET}"}},
                status_code=200,
            )

        with mock.patch("requests.post", side_effect=fake_post):
            with self.assertRaises(RuntimeError) as ctx:
                _call_opencode(
                    [(_IMAGE_URI, "p")], "deepseek-v4.1-flash", _PROXY_URL, _SECRET, 10
                )

        self.assertNotIn(_SECRET, str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

    def test_missing_key_sends_no_authorization_header(self) -> None:
        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(headers=headers)
            return _FakeResponse({"choices": [{"message": {"content": "ok"}}]})

        with mock.patch("requests.post", side_effect=fake_post):
            with mock.patch("kokoro.core.token_usage.record_usage"):
                _call_opencode(
                    [(_IMAGE_URI, "p")], "deepseek-v4.1-flash", _PROXY_URL, None, 10
                )
        self.assertNotIn("Authorization", captured["headers"])


class ExistingBackendCompatibilityTests(unittest.TestCase):
    def test_ollama_backend_unchanged(self) -> None:
        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(url=url, payload=json)
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": "本地"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )

        with mock.patch("requests.post", side_effect=fake_post):
            with mock.patch("kokoro.core.token_usage.record"):
                text = _vision_result(
                    [(_IMAGE_URI, "p")],
                    "qwen2.5vl:3b",
                    "ollama",
                    "http://127.0.0.1:11434",
                    None,
                    20,
                )

        self.assertEqual(text, "本地")
        self.assertEqual(captured["url"], "http://127.0.0.1:11434/v1/chat/completions")
        self.assertEqual(captured["payload"]["model"], "qwen2.5vl:3b")
        self.assertIsInstance(captured["payload"]["messages"][0]["content"][1]["image_url"], dict)

    def test_dashscope_backend_unchanged(self) -> None:
        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(url=url, headers=headers)
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": "云端"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1},
                }
            )

        with mock.patch("requests.post", side_effect=fake_post):
            with mock.patch("kokoro.core.config.load", return_value={"vision_api_key": "ds-key"}):
                with mock.patch("kokoro.core.token_usage.record"):
                    text = _vision_result(
                        [(_IMAGE_URI, "p")], "qwen-vl-plus", "dashscope", None, None, 20
                    )

        self.assertEqual(text, "云端")
        self.assertEqual(captured["url"], DASHSCOPE_URL)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer ds-key")


class PublicEntryTests(unittest.TestCase):
    def test_analyze_image_uses_opencode_backend_from_config(self) -> None:
        from kokoro.action.tools.observe_screen.vision_public import analyze_image

        captured: dict = {}

        def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
            captured.update(url=url, payload=json)
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                }
            )

        env = _opencode_env()
        with mock.patch(
            "kokoro.core.config.load",
            return_value={"vision_backend": "opencode", "vision_model": "qwen-vl-plus"},
        ), env[0], env[1], env[2]:
            with mock.patch("requests.post", side_effect=fake_post):
                with mock.patch("kokoro.core.token_usage.record_usage"):
                    text = analyze_image(
                        _IMAGE_URI, "看图", timeout=20, function="qq_image_understand"
                    )

        self.assertEqual(text, "ok")
        self.assertEqual(captured["url"], _PROXY_URL + "/chat/completions")
        self.assertEqual(captured["payload"]["model"], "deepseek-v4.1-flash")
        uri = captured["payload"]["messages"][0]["content"][1]["image_url"]["url"]
        self.assertEqual(uri, _IMAGE_URI)


if __name__ == "__main__":
    unittest.main()
