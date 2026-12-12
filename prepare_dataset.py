"""
prepare_dataset.py
------------------
Reorganizes the DAWN dataset from its original flat structure into
the train/val split format required by YOLOv8 training.

Four weather conditions used:
  fog   → datasets/dawn/fog/Fog/           + Fog_YOLO_darknet/
  rain  → datasets/dawn/rain/Rain/         + Rain_YOLO_darknet/
  snow  → datasets/dawn/snow/Snow/         + Snow_YOLO_darknet/
  sand  → datasets/dawn/Sand/Sand/         + Sand_YOLO_darknet/

Target structure (for each condition):
  datasets/dawn/{condition}/
      images/train/   ← 80% of images
      images/val/     ← 20% of images
      labels/train/   ← matching YOLO label .txt files
      labels/val/

Run: py prepare_dataset.py
"""

import os
import shutil
import random
from pathlib import Path

random.seed(42)  # reproducible split

BASE_DIR = "datasets/dawn"

# Mapping: output condition name → (base_dir, img_subfolder, label_subfolder)
# Sand lives one level deeper: datasets/dawn/Sand/Sand/
WEATHER_MAP = {
    "fog"  : ("fog",        "Fog",   "Fog_YOLO_darknet"),
    "rain" : ("rain",       "Rain",  "Rain_YOLO_darknet"),
    "snow" : ("snow",       "Snow",  "Snow_YOLO_darknet"),
    "sand" : ("Sand/Sand",  "",      "Sand_YOLO_darknet"),  # images sit directly in Sand/Sand/
}

TRAIN_SPLIT = 0.8   # 80% train, 20% val

print("\n========================================")
print("   DAWN Dataset Preparation Script")
print("   Conditions: fog | rain | snow | sand")
print("========================================\n")

for condition, (rel_dir, img_subfolder, label_subfolder) in WEATHER_MAP.items():

    # Source: image directory
    if img_subfolder:
        src_img_dir   = os.path.join(BASE_DIR, rel_dir, img_subfolder)
        src_label_dir = os.path.join(BASE_DIR, rel_dir, img_subfolder, label_subfolder)
    else:
        # sand: images are directly in Sand/Sand/, labels in Sand/Sand/Sand_YOLO_darknet/
        src_img_dir   = os.path.join(BASE_DIR, rel_dir)
        src_label_dir = os.path.join(BASE_DIR, rel_dir, label_subfolder)

    # Destination: always written to datasets/dawn/{condition}/
    out_base        = os.path.join(BASE_DIR, condition)
    dst_train_img   = os.path.join(out_base, "images", "train")
    dst_val_img     = os.path.join(out_base, "images", "val")
    dst_train_label = os.path.join(out_base, "labels", "train")
    dst_val_label   = os.path.join(out_base, "labels", "val")

    if not os.path.exists(src_img_dir):
        print(f"  [SKIP] {condition} — source folder not found: {src_img_dir}")
        continue
    if not os.path.exists(src_label_dir):
        print(f"  [SKIP] {condition} — label folder not found: {src_label_dir}")
        continue

    # Collect image+label pairs
    images = sorted([
        f for f in os.listdir(src_img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    paired = []
    for img in images:
        stem      = Path(img).stem
        label_txt = os.path.join(src_label_dir, f"{stem}.txt")
        if os.path.exists(label_txt):
            paired.append(img)

    if not paired:
        print(f"  [SKIP] {condition} — no image+label pairs found")
        continue

    # Shuffle and split 80/20
    random.shuffle(paired)
    split_idx   = int(len(paired) * TRAIN_SPLIT)
    train_files = paired[:split_idx]
    val_files   = paired[split_idx:]

    # Create destination folders
    for d in [dst_train_img, dst_val_img, dst_train_label, dst_val_label]:
        os.makedirs(d, exist_ok=True)

    # Copy files
    for img_file in train_files:
        stem = Path(img_file).stem
        shutil.copy(os.path.join(src_img_dir,   img_file),        os.path.join(dst_train_img,   img_file))
        shutil.copy(os.path.join(src_label_dir, f"{stem}.txt"),   os.path.join(dst_train_label, f"{stem}.txt"))

    for img_file in val_files:
        stem = Path(img_file).stem
        shutil.copy(os.path.join(src_img_dir,   img_file),        os.path.join(dst_val_img,   img_file))
        shutil.copy(os.path.join(src_label_dir, f"{stem}.txt"),   os.path.join(dst_val_label, f"{stem}.txt"))

    print(f"  [OK] {condition:6s} -> {len(train_files):4d} train | {len(val_files):4d} val  (src: {src_img_dir})")

print("\n========================================")
print("  Dataset ready! Now run:")
print("  py train_yolo_models.py")
print("========================================\n")
