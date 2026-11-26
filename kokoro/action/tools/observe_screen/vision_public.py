"""Public vision analysis workflows."""

from __future__ import annotations

import logging
import time

from kokoro.core import prompts
from kokoro.action.tools.observe_screen.vision_apps import format_apps, get_foreground_app, get_running_apps
from kokoro.action.tools.observe_screen.vision_backend import _vision_result
from kokoro.action.tools.observe_screen.vision_config import resolve_vision_route
from kokoro.action.tools.observe_screen.vision_screenshot import screenshot_to_base64

logger = logging.getLogger("vision")


def analyze_image(
    image_uri: str,
    prompt: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    backend: str | None = None,
    timeout: int = 120,
    function: str = "vision",
) -> str:
    """Send a single image + prompt to the vision model and return the text response.

    Parameters
    ----------
    image_uri : str
        ``data:image/...;base64,...`` URI.
    prompt : str
        Text prompt sent alongside the image.
    model : str | None
        Model name.  ``None`` resolves from config: for ``opencode`` this is
        ``vision_opencode_model`` when set, otherwise ``llm_model``; for
        ``dashscope`` / ``ollama`` it is ``vision_model`` or the backend default.
        A non-placeholder explicit value wins for every backend.
    base_url : str | None
        Endpoint override.  Used by ``ollama`` (default ``llm_url``) and
        ``opencode`` (default ``deepseek_base_url``).  DashScope always uses its
        fixed endpoint.
    api_key : str | None
        ``dashscope``: DashScope key, falling back to ``vision_api_key`` and then
        ``DASHSCOPE_API_KEY``.  ``opencode``: proxy key, falling back to
        ``deepseek_api_key`` / ``DEEPSEEK_API_KEY``.  Unused by ``ollama``.
    backend : str | None
        ``"opencode"`` (default), ``"dashscope"`` or ``"ollama"``.  Falls back to
        config key ``vision_backend``, then to ``"opencode"``.
    timeout : int
        HTTP request timeout in seconds.
    """
    backend, model = resolve_vision_route(backend, model)
    return _vision_result([(image_uri, prompt)], model, backend, base_url, api_key, timeout, function=function)


def batch_analyze_images(
    items: list[tuple[str, str]],
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    backend: str | None = None,
    timeout: int = 120,
    function: str = "vision",
) -> str:
    """Send multiple (image_uri, prompt) pairs in a single vision API call.

    Each pair becomes a separate user message. The model processes all images
    in one request and returns a combined response.

    Useful for analyzing multiple screenshots, comparing screen states, or
    running different analyses in a single call.

    Parameters
    ----------
    items : list[tuple[str, str]]
        List of ``(image_data_uri, prompt_text)`` pairs.
    model : str | None
        Model name.  See :func:`analyze_image` for the resolution order.
    base_url : str | None
        Endpoint override for ``ollama`` / ``opencode``.  See :func:`analyze_image`.
    api_key : str | None
        Credential for ``dashscope`` / ``opencode``.  See :func:`analyze_image`.
    backend : str | None
        ``"opencode"`` (default), ``"dashscope"`` or ``"ollama"``.  See
        :func:`analyze_image`.
    timeout : int
        HTTP request timeout in seconds.
    """
    if not items:
        return ""
    backend, model = resolve_vision_route(backend, model)
    return _vision_result(items, model, backend, base_url, api_key, timeout, function=function)


def describe(
    prompt: str = "",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    backend: str | None = None,
    timeout: int = 120,
    function: str = "vision_describe",
) -> str:
    """Capture full screen and run vision recognition.

    Parameters
    ----------
    prompt : str
        Text prompt sent alongside the image.

    ``model``, ``base_url``, ``api_key`` and ``backend`` follow
    :func:`analyze_image`.
    """
    if not prompt:
        prompt = prompts.get("vision.describe_default", "请详细描述这张图片中的内容")
    backend, model = resolve_vision_route(backend, model)

    t0 = time.time()
    image_uri = screenshot_to_base64()
    logger.info("screenshot captured in %.1fs", time.time() - t0)

    t1 = time.time()
    result = _vision_result([(image_uri, prompt)], model, backend, base_url, api_key, timeout, function=function)
    logger.info("vision response in %.1fs", time.time() - t1)
    return result


def detect_desktop(
    prompt: str = "",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    backend: str | None = None,
    timeout: int = 120,
    function: str = "vision_detect_desktop",
) -> str:
    """Capture screenshot, enumerate running windows, and describe the full desktop state.

    Combines the vision model's reading of the screenshot with live process
    information so you get both *what is visually on screen* and *what
    applications are running in the background*.

    ``model``, ``base_url``, ``api_key`` and ``backend`` follow
    :func:`analyze_image`.  Returns the model's text response.
    """
    backend, model = resolve_vision_route(backend, model)

    # --- gather system info ---
    t0 = time.time()
    image_uri = screenshot_to_base64()
    apps = get_running_apps()
    foreground = get_foreground_app()
    app_text = format_apps(apps, foreground)
    logger.info("gathered %d apps + screenshot in %.1fs", len(apps), time.time() - t0)

    # --- compose prompt ---
    suffix = prompts.format_prompt("vision.analyze_suffix", app_text=app_text)
    full_prompt = f"{prompt}{suffix}"

    t1 = time.time()
    result = _vision_result([(image_uri, full_prompt)], model, backend, base_url, api_key, timeout, function=function)
    logger.info("vision response in %.1fs", time.time() - t1)
    return result
