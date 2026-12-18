"""Prepare a local Postman collection or explicitly upload one JPEG via Postman CLI."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from cloudinary_config import UploadSettings, load_settings

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "postman" / "Cloudinary-ESP32-CAM.postman_collection.json"


def render(settings: UploadSettings, image: str | None = None) -> str:
    collection = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    values = {"cloud_name": settings.cloud, "upload_preset": settings.preset}
    for variable in collection["variable"]:
        variable["value"] = values.get(variable["key"], "")
    if image:
        fields = collection["item"][0]["request"]["body"]["formdata"]
        next(field for field in fields if field["key"] == "file")["src"] = image
    return json.dumps(collection, ensure_ascii=False, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--sample", action="store_true", help="Upload a synthetic JPEG to Cloudinary")
    actions.add_argument("--send", type=Path, metavar="JPG", help="Upload this JPEG to Cloudinary")
    args = parser.parse_args()
    try:
        settings = load_settings(ROOT / ".env")
    except ValueError as exc:
        parser.error(str(exc))
    if not args.sample and not args.send:
        output = ROOT / ".pio" / "postman" / TEMPLATE.name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render(settings), encoding="utf-8")
        print(f"Import in Postman: {output}")
        return 0

    cli = shutil.which("postman")
    if not cli:
        parser.error("Postman CLI is required for --sample or --send.")
    from PIL import Image
    with tempfile.TemporaryDirectory(prefix="cam-postman-") as folder:
        directory = Path(folder)
        jpg = directory / "plant.jpg"
        if args.sample:
            Image.new("RGB", (16, 16), "green").save(jpg, "JPEG")
        else:
            with Image.open(args.send) as image:
                if image.format != "JPEG":
                    parser.error("Expected a JPEG file.")
                image.load()
            shutil.copyfile(args.send, jpg)
        local = directory / TEMPLATE.name
        local.write_text(render(settings, jpg.name), encoding="utf-8")
        return subprocess.run(
            [cli, "collection", "run", str(local), "--working-dir", folder,
             "--no-insecure-file-read", "--bail", "--timeout-request", "30000"],
            cwd=directory, check=False, timeout=100,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
