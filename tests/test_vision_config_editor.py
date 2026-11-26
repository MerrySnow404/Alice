"""Config editor option coverage for the vision backend.

The editor page must list every backend and must not silently reset a config
value (e.g. ``opencode``) that its combo box does not know about.  A Qt
application is required, so the tests skip when PySide6 cannot start.
"""

from __future__ import annotations

import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from kokoro.action.tools.observe_screen.vision_config import BACKENDS

try:
    from PySide6.QtWidgets import QApplication, QComboBox

    import config_editor

    _QT_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - environment without Qt
    _QT_IMPORT_ERROR = exc

_APP = None


def _ensure_app() -> bool:
    """Create the shared QApplication, or report that Qt cannot start."""
    global _APP
    if _QT_IMPORT_ERROR is not None:
        return False
    if QApplication.instance() is not None:
        return True
    try:
        _APP = QApplication([])
    except Exception:  # pragma: no cover - headless environment
        return False
    return True


@unittest.skipIf(_QT_IMPORT_ERROR is not None, f"PySide6 unavailable: {_QT_IMPORT_ERROR}")
class VisionEditorOptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not _ensure_app():
            raise unittest.SkipTest("Qt application could not start")

    def test_editor_backends_match_runtime_backends(self) -> None:
        self.assertEqual(list(config_editor.VISION_BACKENDS), list(BACKENDS))
        self.assertEqual(config_editor.VISION_BACKENDS[0], "opencode")

    def test_choice_field_selects_opencode(self) -> None:
        field = config_editor.ChoiceField(
            "vision_backend", QComboBox(), list(config_editor.VISION_BACKENDS)
        )
        field.set_value("opencode")
        self.assertEqual(field.get_value(), "opencode")

    def test_choice_field_keeps_unknown_value(self) -> None:
        field = config_editor.ChoiceField("vision_backend", QComboBox(), ["dashscope"])
        field.set_value("opencode")
        self.assertEqual(field.get_value(), "opencode")

    def test_vision_page_reads_opencode_and_override(self) -> None:
        cfg = {
            "vision_backend": "opencode",
            "vision_model": "qwen-vl-plus",
            "vision_opencode_model": "deepseek-v4.1-pro",
            "vision_max_pixels": 921600,
        }
        page, fields = config_editor.build_vision_page(cfg)
        self.addCleanup(page.deleteLater)
        values = {f.key: f.get_value() for f in fields}
        self.assertEqual(values["vision_backend"], "opencode")
        self.assertEqual(values["vision_model"], "qwen-vl-plus")
        self.assertEqual(values["vision_opencode_model"], "deepseek-v4.1-pro")
        self.assertEqual(values["vision_max_pixels"], 921600)

    def test_toml_vision_writes_dashscope_when_explicitly_selected(self) -> None:
        text = config_editor.toml_vision(
            {"vision_backend": "dashscope", "vision_model": "qwen-vl-plus"}
        )
        self.assertIn('vision_backend = "dashscope"', text)

    def test_save_round_trip_keeps_vision_route(self) -> None:
        values = {
            "vision_backend": "opencode",
            "vision_model": "qwen-vl-plus",
            "vision_opencode_model": "deepseek-v4.1-pro",
            "vision_api_key": "",
            "vision_max_pixels": 921600,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "99_editor_overrides.toml"
            config_editor.write_config_toml(path, dict(values))
            saved = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["vision_backend"], "opencode")
        self.assertEqual(saved["vision_opencode_model"], "deepseek-v4.1-pro")
        self.assertEqual(saved["vision_model"], "qwen-vl-plus")

    def test_window_collects_vision_page_values(self) -> None:
        synthetic = {
            "vision_backend": "opencode",
            "vision_model": "qwen-vl-plus",
            "vision_opencode_model": "",
            "vision_max_pixels": 921600,
        }
        with mock.patch.object(config_editor, "load_config_toml", return_value=dict(synthetic)), \
                mock.patch.object(config_editor, "load_json_file", return_value={}):
            window = config_editor.ConfigEditorWindow()
        self.addCleanup(window.deleteLater)
        vision_index = next(
            i for i, (page_id, _builder) in window._nav_map.items() if page_id == "vision"
        )
        window._show_page(vision_index)
        collected = window._collect_page_values("vision")
        self.assertEqual(collected["vision_backend"], "opencode")
        self.assertEqual(collected["vision_opencode_model"], "")
        self.assertEqual(collected["vision_max_pixels"], 921600)

    def test_toml_vision_default_is_opencode(self) -> None:
        text = config_editor.toml_vision({})
        self.assertIn('vision_backend = "opencode"', text)


if __name__ == "__main__":
    unittest.main()
