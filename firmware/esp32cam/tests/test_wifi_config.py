from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock


class WifiConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.local = self.root / ".env.wifi"
        self.header = self.root / ".pio" / "wifi-config" / "wifi_config.h"

    def build(self):
        env = Mock()
        env.subst.return_value = str(self.root)
        script = Path(__file__).resolve().parents[1] / "configure_wifi.py"
        runpy.run_path(str(script), init_globals={"env": env, "Import": Mock()})
        env.Prepend.assert_called_once_with(CPPPATH=[str(self.header.parent)])

    def test_setup_password_survives_rebuild_and_clean(self):
        self.build()
        line = self.local.read_text().strip()
        self.assertRegex(line, r"^WIFI_SETUP_PASSWORD=[a-f0-9]{16}$")
        header = self.header.read_text()
        self.assertIn(line.split("=", 1)[1], header)
        self.header.unlink()
        self.build()
        self.assertEqual(self.header.read_text(), header)
        self.assertFalse((self.root / ".env").exists())

    def test_accepts_setup_password_length_limits(self):
        for size in (8, 63):
            value = "7" * size
            self.local.write_text(f"WIFI_SETUP_PASSWORD={value}\n")
            self.build()
            self.assertIn(f'"{value}"', self.header.read_text())

    def test_rejects_unsafe_config_without_overwriting_it(self):
        for value in ("", "x" * 7, 'bad"quote-in-config', "x" * 64,
                      "x" * 12 + "\nOTHER=value"):
            line = f"WIFI_SETUP_PASSWORD={value}\n"
            self.local.write_text(line)
            with self.assertRaisesRegex(SystemExit, "Check WIFI_SETUP_PASSWORD"):
                self.build()
            self.assertEqual(self.local.read_text(), line)
            self.assertFalse(self.header.exists())
