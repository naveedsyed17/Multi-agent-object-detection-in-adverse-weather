"""Load YOLO-format ground truth from DAWN label files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import detection_config as cfg


@dataclass
class GroundTruthBox:
    class_name: str
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float

    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


def yolo_line_to_box(parts: list[str], img_w: int, img_h: int) -> GroundTruthBox | None:
    cls_id = int(float(parts[0]))
    name = cfg.DAWN_LABEL_ID_TO_NAME.get(cls_id)
    if name is None:
        return None
    cx, cy, w, h = map(float, parts[1:5])
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return GroundTruthBox(name, cls_id, x1, y1, x2, y2)


def load_ground_truth(label_path: str | Path, img_w: int, img_h: int) -> list[GroundTruthBox]:
    path = Path(label_path)
    if not path.is_file():
        return []
    boxes: list[GroundTruthBox] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        box = yolo_line_to_box(parts, img_w, img_h)
        if box is not None:
            boxes.append(box)
    return boxes


def label_path_for_image(image_path: str | Path) -> Path:
    """datasets/dawn/{cond}/images/val/foo.jpg -> .../labels/val/foo.txt"""
    p = Path(image_path)
    parts = list(p.parts)
    if "images" in parts:
        idx = parts.index("images")
        parts[idx] = "labels"
        return Path(*parts).with_suffix(".txt")
    return p.with_suffix(".txt")


def collect_val_images(dawn_dir: str = cfg.DAWN_DIR) -> list[tuple[str, Path]]:
    """
    Collects validation/test image paths across weather condition folders.
    Supports case-insensitive condition matching and both 'val' and 'test' splits.
    """
    images: list[tuple[str, Path]] = []
    base_path = Path(dawn_dir)
    if not base_path.is_dir():
        return images

    # Scan directories in base_path
    existing_dirs = {d.name.lower(): d for d in base_path.iterdir() if d.is_dir()}

    for cond in cfg.DAWN_CONDITIONS:
        cond_dir = existing_dirs.get(cond.lower())
        if cond_dir is None:
            continue

        # Look in images/val or images/test or images
        for split in ("val", "test"):
            img_dir = cond_dir / "images" / split
            if img_dir.is_dir():
                for p in sorted(img_dir.glob("*.*")):
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                        images.append((cond, p))
                break
        else:
            img_dir = cond_dir / "images"
            if img_dir.is_dir():
                for p in sorted(img_dir.glob("*.*")):
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                        images.append((cond, p))

    return images
