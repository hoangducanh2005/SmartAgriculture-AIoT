"""Read the public upload settings for cloudinary_postman.py."""

import os
import re
from pathlib import Path
from typing import NamedTuple


class UploadSettings(NamedTuple):
    cloud: str
    preset: str


def load_settings(path: Path) -> UploadSettings:
    defaults = {"CLOUDINARY_CLOUD_NAME": "", "CLOUDINARY_UPLOAD_PRESET": ""}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            key = key.strip()
            if not sep or key not in defaults:
                continue
            value = value.split("#", 1)[0].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            defaults[key] = value
    values = {k: os.environ.get(k, v).strip() for k, v in defaults.items()}
    for key in ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_UPLOAD_PRESET"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", values[key]):
            raise ValueError(f"Check {key} in {path.name} (letters, digits, '_' or '-').")
    return UploadSettings(values["CLOUDINARY_CLOUD_NAME"], values["CLOUDINARY_UPLOAD_PRESET"])
