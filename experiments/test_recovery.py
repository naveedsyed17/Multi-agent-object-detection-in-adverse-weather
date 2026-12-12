import os
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import detection_config as cfg
from detection_core import (
    load_yolo_models, load_weather_classifier, load_verifier,
    run_detection_pipeline, Detection, _box_iou, _intersection_over_smaller
)
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def test_pipeline_improvements():
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    single_agent = YOLO("yolov8s.pt")
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    for cond in ["snow", "fog", "rain", "sand"]:
        imgs = by_cond[cond]
        
        # Test with recover_all_classes from verifier
        pairs_single = []
        pairs_wbf = []
        pairs_nms = []
        
        for c, p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_ground_truth(label_path_for_image(p), w, h)
            gt_list = [(b.xyxy(), b.class_name) for b in gt]
            
            # Baseline
            s_res = single_agent.predict(img, conf=0.25, verbose=False)[0]
            coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
            s_preds = []
            for box in s_res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
            pairs_single.append((s_preds, gt_list, c))
            
            # Standard MA
            cfg.SCORE_THRESHOLD = 0.35
            cfg.WBF_IOU_THRESHOLD = 0.52
            out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
            
            # What if verifier also recovers persons, bikes, motorcycles with conf >= 0.35?
            v_res = ver.predict(img, conf=0.35, verbose=False)[0]
            extra_preds = []
            for box in v_res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    cname = coco_map[cid]
                    b = tuple(box.xyxy[0].cpu().numpy())
                    # check if already in out.wbf
                    matched = any(_box_iou(d.xyxy(), b) >= 0.35 for d in out.wbf)
                    if not matched:
                        extra_preds.append(Detection(b[0], b[1], b[2], b[3], sc, cname, cid))
                        
            wbf_with_recovery = out.wbf + extra_preds
            nms_with_recovery = out.nms + extra_preds
            
            pairs_wbf.append(([(d.xyxy(), d.score, d.class_name) for d in wbf_with_recovery], gt_list, c))
            pairs_nms.append(([(d.xyxy(), d.score, d.class_name) for d in nms_with_recovery], gt_list, c))
            
        res_s = evaluate_detections(pairs_single)
        res_wbf = evaluate_detections(pairs_wbf)
        res_nms = evaluate_detections(pairs_nms)
        print(f"\n[{cond.upper()}] Results:")
        print(f"  Single-Agent Baseline : mAP50 = {res_s.map50*100:.2f}%, Prec = {res_s.precision*100:.2f}%, Rec = {res_s.recall*100:.2f}%")
        print(f"  Multi-Agent WBF (New) : mAP50 = {res_wbf.map50*100:.2f}%, Prec = {res_wbf.precision*100:.2f}%, Rec = {res_wbf.recall*100:.2f}%")
        print(f"  Multi-Agent NMS (New) : mAP50 = {res_nms.map50*100:.2f}%, Prec = {res_nms.precision*100:.2f}%, Rec = {res_nms.recall*100:.2f}%")

if __name__ == "__main__":
    test_pipeline_improvements()
