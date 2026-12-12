import os
import sys
import shutil
from pathlib import Path

workspace_root = Path(__file__).resolve().parent
yolo_cfg_root = workspace_root / "runs" / "yolo_config"
(yolo_cfg_root / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg_root)

import torch
from ultralytics import YOLO

# First deploy gentle fog model
fog_best = workspace_root / "runs" / "detect" / "gentle" / "gentle_fog_model" / "weights" / "best.pt"
if fog_best.exists():
    shutil.copy2(fog_best, workspace_root / "models" / "fog_model.pt")
    print(f"[+] Deployed {fog_best} -> models/fog_model.pt")

def train_gentle(weather: str, epochs: int = 6, lr0: float = 0.0003, freeze: int = 10):
    weather_dir_name = "Sand" if weather.lower() == "sand" else weather.lower()
    yaml_path = workspace_root / "datasets" / "dawn" / weather_dir_name / f"{weather.lower()}.yaml"
    if not yaml_path.exists():
        yaml_path = workspace_root / "datasets" / "dawn" / weather_dir_name / f"{weather_dir_name}.yaml"
        
    init_model = workspace_root / "models" / "yolov8s_dawn_init.pt"
    
    print(f"\n=======================================================")
    print(f"  Gentle Fine-Tuning {weather.upper()} (freeze={freeze}, lr0={lr0})")
    print(f"=======================================================")
    
    model = YOLO(str(init_model))
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=640,
        batch=8,
        lr0=lr0,
        lrf=0.2,
        freeze=freeze,
        weight_decay=0.0005,
        name=f"gentle_{weather.lower()}_model",
        project=str(workspace_root / "runs" / "detect" / "gentle"),
        patience=8,
        save=True,
        plots=True,
        val=True,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=True,
    )
    best_pt = workspace_root / "runs" / "detect" / "gentle" / f"gentle_{weather.lower()}_model" / "weights" / "best.pt"
    target_name = "rain_streaks.pt" if weather.lower() == "rain" else f"{weather.lower()}_model.pt"
    dest = workspace_root / "models" / target_name
    if best_pt.exists():
        shutil.copy2(best_pt, dest)
        print(f"[+] Successfully deployed {weather.upper()} -> {dest}")
    return str(best_pt)

if __name__ == "__main__":
    train_gentle("sand", epochs=6, lr0=0.0003, freeze=10)
    train_gentle("rain", epochs=6, lr0=0.0003, freeze=10)
