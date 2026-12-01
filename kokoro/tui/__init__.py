"""Terminal UI package for Alice.

The TUI is a control surface only.  It renders state, asks the shared service
layer (``kokoro.tui.services``) for read-only views, and launches the real
runtime through the single ``cli.py`` entrypoint.  Business logic stays in
``kokoro.core`` and ``kokoro.action``.
"""

from __future__ import annotations

__all__: list[str] = []
