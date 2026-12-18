import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cloudinary_config import load_settings
from cloudinary_postman import render


class CloudinaryConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = self.root / ".env"
        self.env.write_text("CLOUDINARY_CLOUD_NAME=demo\nCLOUDINARY_UPLOAD_PRESET='cam-test'\n"
                            "CLOUDINARY_API_SECRET=never-export-this\n", encoding="utf-8-sig")
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    def test_only_exposes_requested_settings(self):
        collection = render(load_settings(self.env), "test.jpg")
        self.assertIn("demo", collection)
        self.assertIn("cam-test", collection)
        self.assertNotIn("never-export-this", collection)
        requests = json.loads(collection)["item"]
        self.assertEqual(requests[0]["request"]["body"]["formdata"][0]["src"], "test.jpg")
        self.assertEqual(requests[1]["request"]["url"], "{{imageUrl}}")

    def test_missing_config_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "CLOUDINARY_CLOUD_NAME"):
            load_settings(self.root / "missing")
        for bad in ("", "../wrong", 'invalid"preset', "a\r\nb"):
            os.environ["CLOUDINARY_UPLOAD_PRESET"] = bad
            with self.assertRaisesRegex(ValueError, "CLOUDINARY_UPLOAD_PRESET"):
                load_settings(self.env)

    def test_environment_override(self):
        os.environ["CLOUDINARY_CLOUD_NAME"] = "other"
        self.assertEqual(load_settings(self.env).cloud, "other")
