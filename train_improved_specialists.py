import os
import sys
import time
import shutil
from pathlib import Path

# Set YOLO config directory within the workspace to avoid AppData permissions
workspace_root = Path(__file__).resolve().parent
yolo_cfg_root = workspace_root / "runs" / "yolo_config"
(yolo_cfg_root / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg_root)

import torch
from ultralytics import YOLO

import detection_config as cfg

def train_specialist(weather: str, epochs: int = 15, batch: int = 8, lr0: float = 0.003):
    weather_dir_name = "Sand" if weather.lower() == "sand" else weather.lower()
    yaml_path = workspace_root / "datasets" / "dawn" / weather_dir_name / f"{weather.lower()}.yaml"
    if not yaml_path.exists():
        yaml_path = workspace_root / "datasets" / "dawn" / weather_dir_name / f"{weather_dir_name}.yaml"
        
    init_model = workspace_root / "models" / "yolov8s_dawn_init.pt"
    if not init_model.exists():
        raise FileNotFoundError(f"Initial model {init_model} not found!")
        
    print(f"\n=======================================================")
    print(f"  Fine-Tuning {weather.upper()} Specialist from Pretrained DAWN Head")
    print(f"  Init Weights: {init_model}")
    print(f"  Data Config : {yaml_path}")
    print(f"  Epochs      : {epochs}, Batch: {batch}, lr0: {lr0}")
    print(f"  CUDA Device : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"=======================================================")
    
    model = YOLO(str(init_model))
    t0 = time.time()
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        lr0=lr0,
        lrf=0.1,
        weight_decay=0.0005,
        name=f"improved_{weather.lower()}_model",
        project=str(workspace_root / "runs" / "detect" / "improved"),
        patience=10,
        save=True,
        plots=True,
        val=True,
        workers=0,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=True,
    )
    elapsed = time.time() - t0
    best_pt = workspace_root / "runs" / "detect" / "improved" / f"improved_{weather.lower()}_model" / "weights" / "best.pt"
    print(f"[+] Completed {weather} in {elapsed:.1f}s. Best weights: {best_pt}")
    
    # Backup current model if not backed up yet
    target_model_name = "rain_streaks.pt" if weather.lower() == "rain" else f"{weather.lower()}_model.pt"
    active_model_path = workspace_root / "models" / target_model_name
    backup_path = workspace_root / "models" / f"{weather.lower()}_model_backup_v1.pt"
    
    if active_model_path.exists() and not backup_path.exists():
        shutil.copy2(active_model_path, backup_path)
        print(f"[*] Backed up existing model to: {backup_path}")
        
    if best_pt.exists():
        shutil.copy2(best_pt, active_model_path)
        print(f"[+] Successfully deployed new weights to: {active_model_path}")
        
    return str(best_pt)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--weather", type=str, default="fog", choices=["fog", "snow", "sand", "rain", "all"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.003)
    args = parser.parse_args()
    
    weathers = ["fog", "snow"] if args.weather == "all" else [args.weather]
    for w in weathers:
        train_specialist(w, epochs=args.epochs, batch=args.batch, lr0=args.lr0)
