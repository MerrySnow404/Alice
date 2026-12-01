"""Static checks for the double-click TUI launcher and README onboarding.

The launcher is never executed here: these tests only inspect its text, so
they cannot start a TUI process or a LifeRuntime child.
"""

from __future__ import annotations

import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = PROJECT_ROOT / "start_tui.bat"
README = PROJECT_ROOT / "README.md"


class StartTuiLauncherTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = LAUNCHER.read_text(encoding="utf-8", errors="replace")
        self.lower = self.text.lower()

    def test_launcher_is_a_batch_file(self) -> None:
        self.assertTrue(LAUNCHER.is_file())
        self.assertTrue(self.lower.startswith("@echo off"))

    def test_default_page_is_the_character_wizard(self) -> None:
        self.assertIn("--tui-page", self.lower)
        self.assertRegex(self.lower, r'set\s+"?page\s*=\s*characters')
        self.assertNotIn("yuki", self.lower)

    def test_optional_character_and_page_arguments(self) -> None:
        self.assertIn("%~1", self.text)
        self.assertIn("%~2", self.text)
        self.assertIn("-c", self.lower)

    def test_entry_stays_on_cli_py(self) -> None:
        self.assertIn("cli.py", self.lower)
        self.assertIn("--tui", self.lower)
        for forbidden in (
            "text_cli.py",
            "run_multi.py",
            "run_life_runtime_debug.py",
            "--output-mode",
        ):
            self.assertNotIn(forbidden, self.lower)

    def test_missing_python_message_is_friendly_and_pauses(self) -> None:
        self.assertIn("where python", self.lower)
        self.assertIn("where py", self.lower)
        self.assertIn("python.org", self.lower)
        self.assertIn("pause", self.lower)
        self.assertIn("exit /b 1", self.lower)


class ReadmeFirstScreenTests(unittest.TestCase):
    def test_first_screen_covers_double_click_onboarding(self) -> None:
        text = README.read_text(encoding="utf-8", errors="replace")
        first_screen = text[:4000]
        self.assertIn("start_tui.bat", first_screen)
        self.assertIn("Enter", first_screen)
        self.assertIn("打开启动确认", first_screen)
        self.assertIn("按 `y` 才会启动", first_screen)
        self.assertIn("取消", first_screen)
        self.assertIn("启动影响", first_screen)


if __name__ == "__main__":
    unittest.main()
