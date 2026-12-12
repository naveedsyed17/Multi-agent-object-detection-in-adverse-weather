import time
import pickle
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

import detection_config as cfg
from detection_core import load_yolo_models, load_weather_classifier, load_verifier, predict_weather
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth

def cache_predictions(out_file="cached_raw_predictions.pkl"):
    print("Loading models...")
    yolo_models = load_yolo_models()
    weather_model, device = load_weather_classifier()
    verifier = load_verifier()
    images = collect_val_images()
    print(f"Caching raw predictions for {len(images)} images on device {device}...")

    cached_data = []
    t0 = time.time()

    for idx, (cond, img_path) in enumerate(images):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        lbl = label_path_for_image(img_path)
        gt = load_ground_truth(lbl, w, h)
        gt_list = [(b.xyxy(), b.class_name, b.class_id) for b in gt]

        # 1. Weather classifier
        pred_weather, weather_probs = predict_weather(image, weather_model, device)

        # 2. Specialist models predictions (conf=0.05 to capture full PR curve and low-conf options)
        dev = 0 if torch.cuda.is_available() else "cpu"
        raw_model_preds = {}
        for name, model in yolo_models.items():
            res = model.predict(source=image, verbose=False, conf=0.05, iou=0.60, device=dev)[0]
            boxes_data = []
            for b in res.boxes:
                conf = float(b.conf[0].item())
                cls_id = int(b.cls[0].item())
                xyxy = tuple(float(v) for v in b.xyxy[0].cpu().numpy())
                cls_name = cfg.class_id_to_name(cls_id, res.names)
                boxes_data.append((xyxy, conf, cls_id, cls_name))
            raw_model_preds[name] = boxes_data

        # 3. Verifier predictions
        verifier_data = []
        if verifier is not None:
            v_res = verifier.predict(source=image, verbose=False, conf=0.05, iou=0.60, device=dev)[0]
            for b in v_res.boxes:
                conf = float(b.conf[0].item())
                cls_id = int(b.cls[0].item())
                xyxy = tuple(float(v) for v in b.xyxy[0].cpu().numpy())
                raw_name = v_res.names[cls_id]
                verifier_data.append((xyxy, conf, cls_id, raw_name))

        cached_data.append({
            "idx": idx,
            "img_path": str(img_path),
            "condition": cond,
            "width": w,
            "height": h,
            "gt": gt_list,
            "pred_weather": pred_weather,
            "weather_probs": weather_probs,
            "specialists": raw_model_preds,
            "verifier": verifier_data,
        })

        if (idx + 1) % 25 == 0 or idx == len(images) - 1:
            fps = (idx + 1) / (time.time() - t0)
            print(f"  [{idx + 1:3d}/{len(images)}] Cached {img_path.name} ({fps:.2f} FPS)")

    with open(out_file, "wb") as f:
        pickle.dump(cached_data, f)
    print(f"\n[DONE] Cached predictions for {len(cached_data)} images saved to {out_file}")

if __name__ == "__main__":
    cache_predictions()
