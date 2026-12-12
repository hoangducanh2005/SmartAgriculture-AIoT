"""MobileNetV3-Small classifier and checkpoint I/O (one format for train, evaluate, predict, API)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_model(num_classes: int, pretrained: str | None) -> nn.Module:
    """MobileNetV3-Small with its last classifier layer replaced by ``num_classes`` logits.

    ``pretrained`` names a torchvision weight set (e.g. ``IMAGENET1K_V1``); the downloaded file's
    sha256 prefix is checked. ``None`` gives random init (tests, or loading a checkpoint).
    """
    model = mobilenet_v3_small(weights=None)
    if pretrained:
        weights = MobileNet_V3_Small_Weights[pretrained]
        model.load_state_dict(weights.get_state_dict(progress=False, check_hash=True))
    head = model.classifier[-1]
    model.classifier[-1] = nn.Linear(head.in_features, num_classes)
    return model


def save_checkpoint(path: Path, model: nn.Module, meta: dict[str, Any]) -> None:
    """State dict + metadata (classes, preprocessing, metrics...).

    ``meta`` is round-tripped through JSON so it holds only plain types and stays loadable
    with ``weights_only=True`` (e.g. ``torch.__version__`` is a str subclass that is not).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "meta": json.loads(json.dumps(meta))}, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Load with ``weights_only=True`` (no pickled code); returns the model in eval mode and its meta."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    model = build_model(len(meta["classes"]), pretrained=None)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), meta
