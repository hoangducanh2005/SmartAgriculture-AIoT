"""Keep the setup AP password local and stable across rebuilds and pio clean."""

from pathlib import Path
import re
import secrets
import sys

Import("env")  # PlatformIO/SCons
project = Path(env.subst("$PROJECT_DIR"))
path = project / ".env.wifi"
if not path.exists():
    with path.open("x", encoding="ascii") as stream:
        stream.write(f"WIFI_SETUP_PASSWORD={secrets.token_hex(8)}\n")

match = re.fullmatch(r"WIFI_SETUP_PASSWORD=([A-Za-z0-9_-]{8,63})",
                     path.read_text(encoding="utf-8-sig").strip())
if not match:
    sys.exit("Check WIFI_SETUP_PASSWORD in .env.wifi (8-63 letters, digits, '_' or '-').")

generated = project / ".pio" / "wifi-config"
generated.mkdir(parents=True, exist_ok=True)
header = generated / "wifi_config.h"
content = f'#pragma once\n#define WIFI_SETUP_PASSWORD "{match[1]}"\n'
if not header.exists() or header.read_text(encoding="utf-8") != content:
    header.write_text(content, encoding="utf-8")
env.Prepend(CPPPATH=[str(generated)])
