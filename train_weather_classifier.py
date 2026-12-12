"""
train_weather_classifier.py
----------------------------
Trains a ResNet18-based image classifier to predict weather conditions
(fog, rain, snow, clear) from input images. This classifier is used in
bounding_box_aggregation.py to determine which specialist YOLO model
should receive a higher confidence weight.

DAWN Dataset (Detection in Adverse Weather Nature):
  Download from: https://www.kaggle.com/datasets/orvile/dawn-yololabels
  Place extracted folder at: datasets/dawn/

Expected dataset structure (images only, no labels needed here):
  datasets/
  └── dawn/
      ├── fog/
      │   └── images/
      │       ├── train/
      │       └── val/
      ├── rain/
      ├── snow/
      └── clear/

Usage:
  py train_weather_classifier.py                  # train with defaults
  py train_weather_classifier.py --epochs 20      # custom epochs
  py train_weather_classifier.py --lr 0.0005      # custom learning rate
  py train_weather_classifier.py --eval_only      # evaluate saved model only
"""

import argparse
import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import DataLoader, ConcatDataset
from pathlib import Path


# -------------------------------------------------------
# Configuration
# -------------------------------------------------------

BASE_DATASET_DIR  = "datasets/dawn"
OUTPUT_MODEL_PATH = "models/weather_classifier_trained.pt"
DEFAULT_EPOCHS    = 30
DEFAULT_LR        = 0.001
DEFAULT_BATCH     = 16

# Weather classes — must match bounding_box_aggregation.py order
WEATHER_CLASSES = ["fog", "rain", "snow", "sand"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------
# Image transforms
# (must match the transforms used in bounding_box_aggregation.py)
# -------------------------------------------------------
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.ColorJitter(brightness=0.4,      # heavier lighting variation
                           contrast=0.4,
                           saturation=0.3,
                           hue=0.1),
    transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),  # simulate fog/blur
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1))         # simulate occlusion
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------------------------------------------
# Build the ResNet18 model
# -------------------------------------------------------
def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """
    Loads a ResNet50 backbone pretrained on ImageNet and replaces
    the final fully-connected layer for 4-class weather classification.
    Unfreezes layer3 + layer4 for deeper fine-tuning.
    """
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model   = models.resnet50(weights=weights)

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze layer3, layer4 and final FC for fine-tuning
    for layer in [model.layer3, model.layer4, model.fc]:
        for param in layer.parameters():
            param.requires_grad = True

    # Replace final layer
    in_features   = model.fc.in_features
    model.fc      = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )

    return model.to(device)


# -------------------------------------------------------
# Custom Dataset for DAWN weather structure
# -------------------------------------------------------
from torch.utils.data import Dataset
from PIL import Image

class WeatherDataset(Dataset):
    def __init__(self, root_dir: str, split: str, transform=None):
        self.samples = []
        self.transform = transform

        # Handle both 'sand' and 'Sand' folder names
        dir_aliases = {
            "fog": ["fog"],
            "rain": ["rain"],
            "snow": ["snow"],
            "sand": ["sand", "Sand"],
        }

        for idx, weather in enumerate(WEATHER_CLASSES):
            img_dir = None
            for alias in dir_aliases.get(weather, [weather]):
                candidate = os.path.join(root_dir, alias, "images", split)
                if os.path.exists(candidate):
                    img_dir = candidate
                    break

            if img_dir is None:
                print(f"  [WARN] Missing: {root_dir}/{weather}/images/{split} -- skipping {weather}")
                continue

            count = 0
            for file in sorted(os.listdir(img_dir)):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((os.path.join(img_dir, file), idx))
                    count += 1
            print(f"  [DATA] {weather:8s} {split:5s}: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# -------------------------------------------------------
# Training loop
# -------------------------------------------------------
def train_model(
    model     : nn.Module,
    dataloaders: dict,
    dataset_sizes: dict,
    epochs    : int,
    lr        : float,
    output_path: str,
) -> nn.Module:

    criterion = nn.CrossEntropyLoss()
    # Separate LR: lower for pretrained layers, higher for new FC
    optimizer = optim.AdamW([
        {'params': model[-1].layer3.parameters() if hasattr(model, 'layer3') else [], 'lr': lr * 0.1},
        {'params': model[-1].layer4.parameters() if hasattr(model, 'layer4') else [], 'lr': lr * 0.5},
        {'params': model.fc.parameters(), 'lr': lr},
    ], weight_decay=1e-4) if False else optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )

    # OneCycleLR — fast warmup, cosine decay — better than ReduceLROnPlateau
    steps_per_epoch = len(dataloaders['train']) if 'train' in dataloaders else 1
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        pct_start=0.2,
    )

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc       = 0.0

    print(f"\n  Device     : {device}")
    print(f"  Epochs     : {epochs}")
    print(f"  Optimizer  : Adam (lr={lr})")
    print(f"  Classes    : {WEATHER_CLASSES}\n")

    start_time = time.time()

    for epoch in range(epochs):
        print(f"  Epoch [{epoch+1:02d}/{epochs}]", end="")

        for phase in ["train", "val"]:
            if phase not in dataloaders:
                continue

            model.train() if phase == "train" else model.eval()

            running_loss    = 0.0
            running_correct = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                        scheduler.step()   # OneCycleLR steps per batch

                running_loss    += loss.item() * inputs.size(0)
                running_correct += torch.sum(preds == labels.data)

            epoch_loss = running_loss    / dataset_sizes[phase]
            epoch_acc  = running_correct.double() / dataset_sizes[phase]

            print(f"  {phase}: loss={epoch_loss:.4f}  acc={epoch_acc:.4f}", end="")

            if phase == "val":
                if epoch_acc > best_acc:
                    best_acc       = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    torch.save(model, output_path)
                    print(f"  <- best saved [OK]", end="")

        print()

    elapsed = (time.time() - start_time) / 60
    print(f"\n  Training complete in {elapsed:.1f} minutes")
    print(f"  Best val accuracy: {best_acc:.4f}")
    print(f"  Model saved -> {output_path}")

    model.load_state_dict(best_model_wts)
    return model


# -------------------------------------------------------
# Evaluation — per-class accuracy breakdown
# -------------------------------------------------------
def evaluate_model(model: nn.Module, dataloader: DataLoader):
    """Prints per-class precision and overall accuracy."""

    model.eval()

    class_correct = {cls: 0 for cls in WEATHER_CLASSES}
    class_total   = {cls: 0 for cls in WEATHER_CLASSES}
    all_correct   = 0
    all_total     = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs  = inputs.to(device)
            labels  = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            for pred, label in zip(preds, labels):
                cls = WEATHER_CLASSES[label.item()]
                class_total[cls]   += 1
                all_total          += 1
                if pred == label:
                    class_correct[cls] += 1
                    all_correct        += 1

    print(f"\n  Per-class accuracy:")
    print(f"  {'Weather':10s}  {'Correct':>8s}  {'Total':>7s}  {'Acc':>6s}")
    print(f"  {'-'*40}")
    for cls in WEATHER_CLASSES:
        acc = class_correct[cls] / class_total[cls] if class_total[cls] > 0 else 0
        print(f"  {cls:10s}  {class_correct[cls]:>8d}  {class_total[cls]:>7d}  {acc:>5.1%}")

    overall = all_correct / all_total if all_total > 0 else 0
    print(f"  {'-'*40}")
    print(f"  {'Overall':10s}  {all_correct:>8d}  {all_total:>7d}  {overall:>5.1%}\n")


# -------------------------------------------------------
# Main entry point
# -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train ResNet18 weather classifier on DAWN dataset"
    )
    parser.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS,    help="Training epochs")
    parser.add_argument("--lr",          type=float, default=DEFAULT_LR,        help="Learning rate")
    parser.add_argument("--batch",       type=int,   default=DEFAULT_BATCH,     help="Batch size")
    parser.add_argument("--dataset_dir", type=str,   default=BASE_DATASET_DIR,  help="DAWN dataset root")
    parser.add_argument("--output",      type=str,   default=OUTPUT_MODEL_PATH, help="Output .pt path")
    parser.add_argument("--eval_only",   action="store_true",                   help="Skip training, only evaluate saved model")
    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  Weather Classifier Training -- ResNet50 (UPGRADED)")
    print(f"  Dataset : {args.dataset_dir}")
    print(f"  Output  : {args.output}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch}")
    print(f"  LR      : {args.lr}")
    print(f"{'='*55}\n")

    val_ds = WeatherDataset(args.dataset_dir, "val", val_transform)
    dataloaders = {}
    if len(val_ds) > 0:
        dataloaders["val"] = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                                        num_workers=0, pin_memory=True)

    if args.eval_only:
        if not os.path.exists(args.output):
            print(f"  [ERROR] No model found at: {args.output}")
            return
        print(f"  [INFO] Loading model for evaluation only...")
        model = torch.load(args.output, map_location=device, weights_only=False)
        model.eval()
    else:
        # Build fresh model
        model = build_model(num_classes=len(WEATHER_CLASSES), pretrained=True)
        print(f"  ResNet50 loaded (ImageNet pretrained)")
        print(f"  Unfrozen layers: layer3, layer4, fc")
        total_params     = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable params: {trainable_params:,} / {total_params:,}")

        # Build dataset from all weather conditions
        print(f"\n  Loading datasets...")
        
        train_ds = WeatherDataset(args.dataset_dir, "train", train_transform)

        if len(train_ds) == 0:
            print(f"\n  [ERROR] No training data found!")
            print(f"  Download DAWN from: https://www.kaggle.com/datasets/orvile/dawn-yololabels")
            return

        dataloaders["train"] = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                          num_workers=0, pin_memory=True)
        dataset_sizes = {"train": len(train_ds), "val": len(val_ds)}

        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

        # Train
        model = train_model(
            model         = model,
            dataloaders   = dataloaders,
            dataset_sizes = dataset_sizes,
            epochs        = args.epochs,
            lr            = args.lr,
            output_path   = args.output,
        )

    # Evaluate
    print(f"\n  Evaluating on validation set...")
    if "val" in dataloaders:
        evaluate_model(model, dataloaders["val"])
    else:
        print("  [WARN] No validation data available for evaluation.")

    print(f"\n  [OK] Weather classifier ready -> {args.output}")
    print(f"  -> Replace 'models/weather_classification_model.*' with this file")
    print(f"     in bounding_box_aggregation.py\n")


if __name__ == "__main__":
    main()
