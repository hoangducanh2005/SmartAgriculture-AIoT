"""Manifest reading and the torch Dataset used by train and evaluate."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.cv.config import repo_path

REQUIRED_COLUMNS = {"image_id", "path", "label", "class_id", "split"}


def read_manifest(path: Path, classes: Sequence[str]) -> list[dict[str, Any]]:
    """Rows of the P1 manifest; checks columns and that label/class_id agree with ``classes``."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    for r in rows:
        if r["label"] not in classes or classes.index(r["label"]) != int(r["class_id"]):
            raise ValueError(f"{path}: {r['image_id']} label/class_id {r['label']}/{r['class_id']} "
                             f"does not match classes {list(classes)}")
    return rows


def split_rows(rows: Sequence[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["split"] == split]


class ManifestDataset(Dataset):
    """(image tensor, class_id) for manifest rows; images are opened lazily."""

    def __init__(self, rows: Sequence[dict[str, Any]], transform: Callable[[Image.Image], torch.Tensor]) -> None:
        self.rows = list(rows)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        row = self.rows[i]
        with Image.open(repo_path(row["path"])) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(row["class_id"])
