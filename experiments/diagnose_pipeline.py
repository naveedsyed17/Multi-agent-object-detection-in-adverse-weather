import os
import sys
from pathlib import Path

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import cv2
import torch
import numpy as np
from ultralytics import YOLO
import detection_config as cfg
from detection_core import load_yolo_models, load_weather_classifier, load_verifier, run_detection_pipeline
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def diagnose():
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    single_agent = YOLO("yolov8s.pt")
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    print("Total images per condition:")
    for c, imgs in by_cond.items():
        print(f"  {c}: {len(imgs)} images")
        
    for cond in ["fog", "sand", "rain"]:
        imgs = by_cond[cond]
        for score_th in [0.25, 0.35, 0.40]:
            cfg.SCORE_THRESHOLD = score_th
            pairs_single = []
            pairs_wbf = []
            pairs_nms = []
            pairs_solo = []
            
            for c, p in imgs:
                img = cv2.imread(str(p))
                h, w = img.shape[:2]
                gt = load_ground_truth(label_path_for_image(p), w, h)
                gt_list = [(b.xyxy(), b.class_name) for b in gt]
                
                # Single agent
                s_res = single_agent.predict(img, conf=score_th, verbose=False)[0]
                coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
                s_preds = []
                for box in s_res.boxes:
                    cid = int(box.cls[0].item())
                    sc = float(box.conf[0].item())
                    if cid in coco_map:
                        s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
                pairs_single.append((s_preds, gt_list, c))
                
                # Multi-agent
                out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
                pairs_wbf.append(([(d.xyxy(), d.score, d.class_name) for d in out.wbf], gt_list, c))
                pairs_nms.append(([(d.xyxy(), d.score, d.class_name) for d in out.nms], gt_list, c))
                
                resp_dets = [d for d in out.per_model.get(c, []) if d.score >= score_th]
                pairs_solo.append(([(d.xyxy(), d.score, d.class_name) for d in resp_dets], gt_list, c))
                
            res_s = evaluate_detections(pairs_single)
            res_wbf = evaluate_detections(pairs_wbf)
            res_nms = evaluate_detections(pairs_nms)
            res_solo = evaluate_detections(pairs_solo)
            
            print(f"[{cond.upper()}] Thresh={score_th:.2f}:")
            print(f"   Single-Agent : mAP={res_s.map50:.4f}, Prec={res_s.precision:.4f}, Rec={res_s.recall:.4f}, FP={res_s.fp}")
            print(f"   Specialist   : mAP={res_solo.map50:.4f}, Prec={res_solo.precision:.4f}, Rec={res_solo.recall:.4f}, FP={res_solo.fp}")
            print(f"   MA WBF       : mAP={res_wbf.map50:.4f}, Prec={res_wbf.precision:.4f}, Rec={res_wbf.recall:.4f}, FP={res_wbf.fp}")
            print(f"   MA NMS       : mAP={res_nms.map50:.4f}, Prec={res_nms.precision:.4f}, Rec={res_nms.recall:.4f}, FP={res_nms.fp}")

if __name__ == "__main__":
    diagnose()
