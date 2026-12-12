"""Config loading shared by every CV entry point (prepare, train, evaluate, predict, API)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "cv.yaml"
EXPECTED_CLASSES = ["healthy", "stressed"]  # docs/PRD.md §1: 0 = healthy, 1 = stressed


class ConfigError(ValueError):
    """Raised when the YAML config is missing keys or contradicts the PRD."""


def repo_path(p: str | Path) -> Path:
    """Resolve a config path: absolute paths are kept, relative ones are under the repo root."""
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    for key in ("seed", "classes", "dataset", "split", "reports_dir"):
        if key not in cfg:
            raise ConfigError(f"{path}: missing key '{key}'")
    if list(cfg["classes"]) != EXPECTED_CLASSES:
        raise ConfigError(f"{path}: classes must be {EXPECTED_CLASSES} (PRD class ids), got {cfg['classes']}")
    ratios = cfg["split"].get("ratios", {})
    if set(ratios) != {"train", "val", "test"} or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ConfigError(f"{path}: split.ratios must define train/val/test summing to 1, got {ratios}")
    return cfg
