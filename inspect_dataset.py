import os
import sys
from pathlib import Path
from collections import Counter

DAWN_DIR = Path("datasets/dawn")
CONDITIONS = ["fog", "rain", "snow", "sand"]

CLASS_NAMES = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
}

print("=== DAWN DATASET INSPECTION ===")
total_val_imgs = 0
total_val_objs = 0
cond_val_imgs = {}
cond_val_objs = {}
class_counts = Counter()
empty_class_counts = Counter()

# Find condition directories
existing_dirs = {d.name.lower(): d for d in DAWN_DIR.iterdir() if d.is_dir()}

for cond in CONDITIONS:
    cdir = existing_dirs.get(cond)
    if not cdir:
        print(f"Missing condition dir: {cond}")
        continue
    
    # Check splits
    train_imgs = list((cdir / "images" / "train").glob("*.*")) if (cdir / "images" / "train").exists() else []
    val_imgs = list((cdir / "images" / "val").glob("*.*")) if (cdir / "images" / "val").exists() else []
    test_imgs = list((cdir / "images" / "test").glob("*.*")) if (cdir / "images" / "test").exists() else []
    
    print(f"\nCondition: {cond}")
    print(f"  Train images: {len(train_imgs)}")
    print(f"  Val images: {len(val_imgs)}")
    print(f"  Test images: {len(test_imgs)}")
    
    cond_objs = 0
    val_labels_dir = cdir / "labels" / "val"
    for img_p in val_imgs:
        lbl_p = val_labels_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        lines = lbl_p.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                cls_id = int(float(parts[0]))
                if cls_id in CLASS_NAMES:
                    class_counts[CLASS_NAMES[cls_id]] += 1
                    cond_objs += 1
                else:
                    empty_class_counts[cls_id] += 1
    
    cond_val_imgs[cond] = len(val_imgs)
    cond_val_objs[cond] = cond_objs
    total_val_imgs += len(val_imgs)
    total_val_objs += cond_objs
    print(f"  GT objects in val: {cond_objs}")

print("\n=== TOTALS ===")
print(f"Total val images: {total_val_imgs}")
print(f"Total valid GT objects: {total_val_objs}")
print("\n=== CLASS DISTRIBUTION IN VAL ===")
for cls_name in ["person", "bicycle", "car", "motorcycle", "bus", "truck"]:
    cnt = class_counts[cls_name]
    pct = (cnt / total_val_objs * 100) if total_val_objs > 0 else 0
    print(f"  {cls_name:<12}: {cnt:5d} ({pct:6.2f}%)")

if empty_class_counts:
    print("\n=== UNEXPECTED / EMPTY CLASSES IN VAL ===")
    for cid, cnt in empty_class_counts.items():
        print(f"  Class {cid}: {cnt}")
