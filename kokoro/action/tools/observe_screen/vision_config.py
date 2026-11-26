"""Vision backend configuration constants and route resolution.

The default route is ``opencode``: the OpenCode proxy (OpenAI-compatible
DeepSeek endpoint from ``deepseek_base_url``) using ``llm_model`` unless
``vision_opencode_model`` overrides it.  DashScope and Ollama stay available
as explicit choices through ``vision_backend`` / the ``backend`` argument.
"""

from __future__ import annotations

import re

from kokoro.core import config as cfg

KEY_BACKEND = "vision_backend"
KEY_API_KEY = "vision_api_key"
KEY_MODEL = "vision_model"
KEY_OPENCODE_MODEL = "vision_opencode_model"

BACKEND_DASHSCOPE = "dashscope"
BACKEND_OLLAMA = "ollama"
BACKEND_OPENCODE = "opencode"

BACKENDS = (BACKEND_OPENCODE, BACKEND_DASHSCOPE, BACKEND_OLLAMA)
DEFAULT_BACKEND = BACKEND_OPENCODE

DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DEFAULT_DASHSCOPE_MODEL = "qwen-vl-plus"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:3b"

# Model names that describe the dashscope/ollama routes.  When the opencode
# backend is selected these are placeholders inherited from the generic
# vision_model default, not per-call overrides.
_VISION_PLACEHOLDER_MODELS = (
    DEFAULT_DASHSCOPE_MODEL,
    DEFAULT_OLLAMA_MODEL,
    "qwen-vl-max",
)


def _max_pixels() -> int:
    """Return max pixel count from config (0 = no scaling)."""
    return cfg.vision_max_pixels()


def opencode_chat_url(base_url: str | None = None) -> str:
    """OpenAI-compatible ``chat/completions`` URL for the opencode proxy.

    The endpoint comes from ``deepseek_base_url`` (the local opencode-go
    proxy), with ``/v1`` appended only when the base has no version suffix.
    """
    base = (base_url or cfg.deepseek_url() or "").strip().rstrip("/")
    if not base:
        raise RuntimeError(
            "opencode vision backend needs the OpenCode proxy endpoint "
            "(deepseek_base_url in config)."
        )
    if not re.search(r"/v\d+$", base):
        base += "/v1"
    return f"{base}/chat/completions"


def resolve_opencode_model(passed_model: str | None = None) -> str:
    """Resolve the model used by the opencode vision route.

    Priority:
    1. A per-call model that is not the generic dashscope/ollama placeholder
       (explicit caller override, e.g. ``[qq.image_understanding].model``).
    2. ``vision_opencode_model`` (explicit override for this route).
    3. ``llm_model`` — the OpenCode DeepSeek chat model (default).
    """
    conf = cfg.load()
    candidate = str(passed_model or "").strip()
    generic = str(conf.get(KEY_MODEL) or "").strip()
    if candidate and candidate != generic and candidate not in _VISION_PLACEHOLDER_MODELS:
        return candidate
    override = str(conf.get(KEY_OPENCODE_MODEL) or "").strip()
    if override:
        return override
    return cfg.llm_model()


def resolve_vision_backend(backend: str | None = None) -> str:
    """Resolve the vision backend: explicit argument, config, then default."""
    value = str(backend or "").strip().lower()
    if not value:
        value = str(cfg.load().get(KEY_BACKEND) or "").strip().lower()
    if not value:
        return DEFAULT_BACKEND
    if value not in BACKENDS:
        raise ValueError(
            f"Unknown vision backend '{value}'; expected one of {', '.join(BACKENDS)}."
        )
    return value


def resolve_vision_model(backend: str, model: str | None = None) -> str:
    """Resolve the model for ``backend`` without performing a request.

    For ``opencode`` the model is the DeepSeek route model (see
    :func:`resolve_opencode_model`).  Other backends use the per-call model,
    then ``vision_model``, then their own default.
    """
    backend = resolve_vision_backend(backend)
    if backend == BACKEND_OPENCODE:
        return resolve_opencode_model(model)
    candidate = str(model or "").strip()
    if candidate:
        return candidate
    configured = str(cfg.load().get(KEY_MODEL) or "").strip()
    if configured:
        # ``vision_model`` is shared between dashscope and ollama; ignore a
        # value that belongs to the other route instead of sending it there.
        if backend == BACKEND_DASHSCOPE and configured == DEFAULT_OLLAMA_MODEL:
            configured = ""
        elif backend == BACKEND_OLLAMA and configured in (DEFAULT_DASHSCOPE_MODEL, "qwen-vl-max"):
            configured = ""
    if configured:
        return configured
    return DEFAULT_DASHSCOPE_MODEL if backend == BACKEND_DASHSCOPE else DEFAULT_OLLAMA_MODEL


def resolve_vision_route(backend: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Resolve ``(backend, model)`` once so one image stays on one route.

    Callers that make more than one request for the same image (for example
    QQ image understanding followed by the sticker-save decision) should use
    this and pass the resolved pair through, instead of re-reading config.
    """
    resolved_backend = resolve_vision_backend(backend)
    return resolved_backend, resolve_vision_model(resolved_backend, model)
