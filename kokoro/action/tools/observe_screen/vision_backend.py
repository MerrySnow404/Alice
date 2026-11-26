"""Vision backend request routing.

Backends
--------
- ``opencode`` (default): OpenCode proxy (OpenAI-compatible DeepSeek route)
  taken from ``deepseek_base_url`` / ``deepseek_api_key``; the model defaults to
  ``llm_model`` and can be overridden with ``vision_opencode_model``.
- ``dashscope``: Aliyun DashScope OpenAI-compatible endpoint (qwen-vl models).
- ``ollama``: local Ollama OpenAI-compatible endpoint.
"""

from __future__ import annotations

import logging
import os

from kokoro.core import config as cfg
from kokoro.core import token_usage
from kokoro.action.tools.observe_screen.vision_config import (
    BACKEND_DASHSCOPE,
    BACKEND_OLLAMA,
    BACKEND_OPENCODE,
    DASHSCOPE_URL,
    KEY_API_KEY,
    opencode_chat_url,
    resolve_vision_route,
)

logger = logging.getLogger("vision")


def _build_messages(items: list[tuple[str, str]]) -> list[dict]:
    """Build a list of user messages, one per (image_uri, prompt) pair."""
    messages = []
    for image_uri, prompt in items:
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_uri}},
            ],
        })
    return messages


def _redact(text: str, secret: str | None) -> str:
    """Remove a credential from text destined for logs or exceptions."""
    if not secret:
        return text
    return text.replace(secret, "***")


def _extract_content(data: dict) -> str:
    """Read assistant text from an OpenAI-compatible chat response.

    ``message.content`` is normally a plain string, but vision proxies may
    answer with a content-part list; both shapes are accepted.
    """
    try:
        content = data["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return ""


def _call_ollama(items: list[tuple[str, str]], model: str, base_url: str, timeout: int, function: str = "vision") -> str:
    import requests

    api_url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": _build_messages(items),
        "stream": False,
    }
    resp = requests.post(api_url, json=payload, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(f"Ollama API error {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    usage = data.get("usage", {})
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    if pt or ct:
        token_usage.record(model, function, pt, ct)
    return data["choices"][0]["message"]["content"]


def _call_dashscope(items: list[tuple[str, str]], model: str, api_key: str, timeout: int, function: str = "vision") -> str:
    import requests

    payload = {
        "model": model,
        "messages": _build_messages(items),
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    resp = requests.post(DASHSCOPE_URL, json=payload, headers=headers, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(f"DashScope API error {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    usage = data.get("usage", {})
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    if pt or ct:
        token_usage.record(model, function, pt, ct)
    return data["choices"][0]["message"]["content"]


def _call_opencode(items: list[tuple[str, str]], model: str, base_url: str | None,
                   api_key: str | None, timeout: int, function: str = "vision") -> str:
    import requests

    api_url = opencode_chat_url(base_url)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": _build_messages(items),
        "stream": False,
    }
    resp = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(
            f"OpenCode vision API error {resp.status_code}: "
            f"{_redact(resp.text[:200], api_key)}"
        )
    data = resp.json()
    if not data.get("choices") and data.get("error"):
        raise RuntimeError(
            f"OpenCode vision API error: {_redact(str(data['error'])[:200], api_key)}"
        )
    token_usage.record_usage(model, function, data.get("usage") or {})
    return _extract_content(data)


def _vision_result(items: list[tuple[str, str]], model: str | None, backend: str | None,
                   base_url: str | None, api_key: str | None, timeout: int,
                   function: str = "vision") -> str:
    """Route a batch of (image_uri, prompt) pairs to the correct backend.

    ``backend`` / ``model`` are resolved before dispatch (idempotent, so
    callers may resolve first and pass the pair back).  Each pair becomes a
    separate user message in a single API request.  Returns the model's
    combined text response.
    """
    backend, model = resolve_vision_route(backend, model)

    if backend == BACKEND_OLLAMA:
        url = (base_url or cfg.llm_url()).rstrip("/")
        logger.info("ollama %s  %s  items=%d  timeout=%ss  function=%s", model, url, len(items), timeout, function)
        return _call_ollama(items, model, url, timeout, function=function)

    if backend == BACKEND_OPENCODE:
        url = opencode_chat_url(base_url)
        key = api_key if api_key is not None else cfg.deepseek_api_key()
        logger.info("opencode %s  %s  items=%d  timeout=%ss  function=%s", model, url, len(items), timeout, function)
        return _call_opencode(items, model, base_url, key, timeout, function=function)

    key = api_key or cfg.load().get(KEY_API_KEY) or os.environ.get("DASHSCOPE_API_KEY") or ""
    if not key:
        raise RuntimeError(
            "DashScope API key not set.  Provide --api-key, set config "
            f"'{KEY_API_KEY}', or export DASHSCOPE_API_KEY."
        )
    logger.info("%s %s  items=%d  timeout=%ss  function=%s", BACKEND_DASHSCOPE, model, len(items), timeout, function)
    return _call_dashscope(items, model, key, timeout, function=function)
