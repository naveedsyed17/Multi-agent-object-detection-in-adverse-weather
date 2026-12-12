import torch
from ultralytics import YOLO

paths = {
    "fog": "models/fog_model.pt",
    "rain": "models/rain_streaks.pt",
    "snow": "models/snow_model.pt",
    "sand": "models/sand_model.pt",
    "yolov8s": "yolov8s.pt",
}

for name, p in paths.items():
    print(f"\n=== Inspecting {name} ({p}) ===")
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        print("  Keys:", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt))
        if isinstance(ckpt, dict):
            if "epoch" in ckpt:
                print("  Trained epochs:", ckpt.get("epoch"))
            if "train_args" in ckpt:
                targs = ckpt.get("train_args", {})
                print("  Train args model:", targs.get("model"))
                print("  Train args imgsz:", targs.get("imgsz"))
                print("  Train args batch:", targs.get("batch"))
                print("  Train args lr0:", targs.get("lr0"))
                print("  Train args epochs:", targs.get("epochs"))
            if "model" in ckpt:
                m = ckpt["model"]
                if hasattr(m, "names"):
                    print("  Model names:", m.names)
                if hasattr(m, "nc"):
                    print("  Model nc:", m.nc)
    except Exception as e:
        print("  Error:", e)
