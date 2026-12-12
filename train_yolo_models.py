"""
train_yolo_models.py
--------------------
Trains four separate YOLOv8 object detection models, each specialised for a
specific weather condition (fog, rain, snow, clear) using the DAWN dataset.

DAWN Dataset (Detection in Adverse Weather Nature):
  Download from: https://www.kaggle.com/datasets/orvile/dawn-yololabels
  Place extracted folder at: datasets/dawn/

Expected dataset structure:
  datasets/
  └── dawn/
      ├── fog/
      │   ├── images/
      │   │   ├── train/
      │   │   └── val/
      │   └── labels/
      │       ├── train/
      │       └── val/
      ├── rain/
      ├── snow/
      └── clear/

Usage:
  py train_yolo_models.py                      # trains all 4 models
  py train_yolo_models.py --weather fog        # trains only fog model
  py train_yolo_models.py --epochs 30          # custom epoch count
  py train_yolo_models.py --resume             # resume interrupted training
"""

import argparse
import os
import time
import yaml
from pathlib import Path
from ultralytics import YOLO


# -------------------------------------------------------
# Configuration
# -------------------------------------------------------

BASE_DATASET_DIR = "datasets/dawn"
OUTPUT_MODEL_DIR = "models/trained"
BASE_MODEL       = "yolov8s.pt"          # YOLOv8 small — good balance of speed vs accuracy
DEFAULT_EPOCHS   = 50
DEFAULT_IMGSZ    = 640
DEFAULT_BATCH    = 2                 # Reduced from 8 to 2 to save memory

# Map weather names to dataset subfolder names
WEATHER_CONDITIONS = {
    "fog"    : "fog",
    "rain"   : "rain",
    "snow"   : "snow",
    "sand"   : "sand",     # sand/dust storm condition
}

# DAWN dataset class names (padded to index 8 to match the dataset's label files)
DAWN_CLASS_NAMES = [
    "empty0",     # 0
    "person",     # 1
    "bicycle",    # 2
    "car",        # 3
    "motorcycle", # 4
    "empty5",     # 5
    "bus",        # 6
    "empty7",     # 7
    "truck"       # 8
]


# -------------------------------------------------------
# Generate YAML config file for each weather condition
# (required by Ultralytics YOLO trainer)
# -------------------------------------------------------
def generate_dataset_yaml(weather: str, dataset_dir: str) -> str:
    """Creates a YOLO dataset .yaml config for the given weather condition."""

    weather_path = os.path.join(dataset_dir, weather)
    yaml_path    = os.path.join(weather_path, f"{weather}.yaml")

    config = {
        "path"  : os.path.abspath(weather_path),
        "train" : "images/train",
        "val"   : "images/val",
        "nc"    : len(DAWN_CLASS_NAMES),
        "names" : DAWN_CLASS_NAMES
    }

    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    print(f"  [YAML] Config written → {yaml_path}")
    return yaml_path


# -------------------------------------------------------
# Validate dataset folder exists before training
# -------------------------------------------------------
def validate_dataset(weather: str, dataset_dir: str) -> bool:
    """Checks that the required dataset folders exist."""

    required_paths = [
        os.path.join(dataset_dir, weather, "images", "train"),
        os.path.join(dataset_dir, weather, "images", "val"),
        os.path.join(dataset_dir, weather, "labels", "train"),
        os.path.join(dataset_dir, weather, "labels", "val"),
    ]

    missing = [p for p in required_paths if not os.path.exists(p)]

    if missing:
        print(f"\n  [ERROR] Missing dataset folders for '{weather}':")
        for p in missing:
            print(f"    ✗ {p}")
        print(f"\n  → Download the DAWN dataset from:")
        print(f"    https://www.kaggle.com/datasets/orvile/dawn-yololabels")
        print(f"  → Extract and place at: {dataset_dir}/\n")
        return False

    # Count images
    train_count = len(list(Path(os.path.join(dataset_dir, weather, "images", "train")).glob("*.*")))
    val_count   = len(list(Path(os.path.join(dataset_dir, weather, "images", "val")).glob("*.*")))
    print(f"  [DATA]  {weather}: {train_count} train images, {val_count} val images")
    return True


# -------------------------------------------------------
# Train a single weather-specialist YOLO model
# -------------------------------------------------------
def train_weather_model(
    weather   : str,
    yaml_path : str,
    epochs    : int,
    imgsz     : int,
    batch     : int,
    resume    : bool,
    output_dir: str,
) -> str:
    """
    Fine-tunes a YOLOv8s model on the given weather-condition dataset.
    Returns the path to the saved best weights (.pt file).
    """

    print(f"\n{'='*55}")
    print(f"  Training: {weather.upper()} model")
    print(f"  Base model : {BASE_MODEL}")
    print(f"  Dataset    : {yaml_path}")
    print(f"  Epochs     : {epochs}")
    print(f"  Image size : {imgsz}")
    print(f"  Batch size : {batch}")
    print(f"{'='*55}\n")

    # Load base YOLOv8 model (pretrained on COCO — gives strong initial weights)
    model = YOLO(BASE_MODEL)

    start_time = time.time()

    # Fine-tune on the weather-specific dataset
    results = model.train(
        data       = yaml_path,
        epochs     = epochs,
        imgsz      = imgsz,
        batch      = batch,
        name       = f"{weather}_model",
        project    = output_dir,
        resume     = resume,
        patience   = 10,            # early stopping if no improvement for 10 epochs
        save       = True,          # save best and last weights
        save_period= 10,            # also save a checkpoint every 10 epochs
        plots      = True,          # generate training plots (loss, mAP curves)
        val        = True,          # run validation after each epoch
        verbose    = True,
        workers    = 0,             # Fixes Windows memory/multiprocessing crash
    )

    elapsed = (time.time() - start_time) / 60
    best_pt = os.path.join(output_dir, f"{weather}_model", "weights", "best.pt")

    print(f"\n  [DONE] {weather} model trained in {elapsed:.1f} minutes")
    print(f"  [SAVED] Best weights → {best_pt}")

    return best_pt


# -------------------------------------------------------
# Main entry point
# -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 weather-specialist models on the DAWN dataset"
    )
    parser.add_argument(
        "--weather",
        type=str,
        default="all",
        choices=list(WEATHER_CONDITIONS.keys()) + ["all"],
        help="Which weather model to train (default: all)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Input image size (default: {DEFAULT_IMGSZ})"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Batch size (default: {DEFAULT_BATCH})"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint"
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=BASE_DATASET_DIR,
        help=f"Path to DAWN dataset root (default: {BASE_DATASET_DIR})"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_MODEL_DIR,
        help=f"Directory to save trained models (default: {OUTPUT_MODEL_DIR})"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Determine which conditions to train
    to_train = list(WEATHER_CONDITIONS.keys()) if args.weather == "all" else [args.weather]

    print(f"\n{'='*55}")
    print(f"  Multi-Agent YOLO Training Pipeline")
    print(f"  Models to train : {', '.join(to_train)}")
    print(f"  Dataset dir     : {args.dataset_dir}")
    print(f"  Output dir      : {args.output_dir}")
    print(f"{'='*55}")

    trained_models = {}
    failed_models  = []

    for weather in to_train:
        print(f"\n[{weather.upper()}] Preparing...")

        # 1. Validate dataset exists
        if not validate_dataset(weather, args.dataset_dir):
            failed_models.append(weather)
            continue

        # 2. Generate YAML config
        yaml_path = generate_dataset_yaml(weather, args.dataset_dir)

        # 3. Train the model
        try:
            best_pt = train_weather_model(
                weather    = weather,
                yaml_path  = yaml_path,
                epochs     = args.epochs,
                imgsz      = args.imgsz,
                batch      = args.batch,
                resume     = args.resume,
                output_dir = args.output_dir,
            )
            trained_models[weather] = best_pt
        except Exception as e:
            print(f"\n  [ERROR] Training failed for '{weather}': {e}")
            failed_models.append(weather)

    # Final summary
    print(f"\n\n{'='*55}")
    print(f"  Training Complete — Summary")
    print(f"{'='*55}")

    if trained_models:
        print(f"\n  ✅ Successfully trained:")
        for weather, path in trained_models.items():
            print(f"     {weather:10s} → {path}")
        print(f"\n  → Copy these .pt files to models/ to use them")
        print(f"     in bounding_box_aggregation.py")

    if failed_models:
        print(f"\n  ❌ Failed (dataset missing):")
        for w in failed_models:
            print(f"     {w}")

    print(f"\n{'='*55}\n")


if __name__ == "__main__":
    main()
