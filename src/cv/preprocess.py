"""Image preprocessing shared by train, evaluate, predict and the API (docs/PRD.md §2-3).

Every path goes through ``Preprocess``: RGB -> letterbox to ``input_size`` (aspect ratio kept,
padding with the ImageNet mean colour so padded pixels normalise to ~0) -> tensor -> ImageNet
normalisation. Training additionally applies ``train_augment`` *before* ``Preprocess``.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

from src.cv.preprocess_np import letterbox, mean_fill  # noqa: F401  (re-exported; one implementation)


class Preprocess:
    """PIL image (any mode) -> float tensor [3, input_size, input_size], ImageNet-normalised."""

    def __init__(self, pre: dict[str, Any]) -> None:
        self.size = int(pre["input_size"])
        self.mean = [float(m) for m in pre["mean"]]
        self.std = [float(s) for s in pre["std"]]
        self.fill = mean_fill(self.mean)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = letterbox(img.convert("RGB"), self.size, self.fill)
        x = TF.pil_to_tensor(img).float().div_(255.0)
        return TF.normalize(x, self.mean, self.std)


def train_augment(aug: dict[str, Any], fill: tuple[int, int, int]) -> Callable[[Image.Image], Image.Image]:
    """Mild geometric/brightness augmentation; colour (hue/saturation) is left untouched."""
    return T.Compose([
        T.RandomHorizontalFlip(float(aug["hflip"])),
        T.RandomVerticalFlip(float(aug["vflip"])),  # top-down view: vertical flip is plausible
        T.RandomRotation(float(aug["rotate_deg"]), interpolation=T.InterpolationMode.BILINEAR, fill=fill),
        T.ColorJitter(brightness=float(aug["brightness"])),
    ])


def build_transform(cfg: dict[str, Any], train: bool) -> Callable[[Image.Image], torch.Tensor]:
    pre = Preprocess(cfg["preprocess"])
    if not train:
        return pre
    return T.Compose([train_augment(cfg["augment"], pre.fill), pre])  # input: RGB PIL image
