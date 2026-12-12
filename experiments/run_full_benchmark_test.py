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
from detection_core import load_yolo_models, load_weather_classifier, load_verifier, run_detection_pipeline
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def run_test():
    cfg.SCORE_THRESHOLD = 0.35
    cfg.WBF_IOU_THRESHOLD = 0.52
    
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    single_agent = YOLO("yolov8s.pt")
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    all_single = []
    all_nms = []
    all_wbf = []
    all_solo = []
    
    print(f"{'Condition':10s} | {'Approach':20s} | {'mAP@0.5':8s} | {'Precision':10s} | {'Recall':8s} | {'TP':5s} | {'FP':5s}")
    print("-" * 75)
    
    for cond in ["fog", "rain", "snow", "sand"]:
        imgs = by_cond[cond]
        pairs_s, pairs_nms, pairs_wbf, pairs_solo = [], [], [], []
        
        for c, p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_ground_truth(label_path_for_image(p), w, h)
            gt_list = [(b.xyxy(), b.class_name) for b in gt]
            
            # Single-Agent
            s_res = single_agent.predict(img, conf=0.25, verbose=False)[0]
            s_preds = []
            for box in s_res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
            pairs_s.append((s_preds, gt_list, c))
            
            # Multi-Agent Pipeline
            out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
            pairs_nms.append(([(d.xyxy(), d.score, d.class_name) for d in out.nms], gt_list, c))
            pairs_wbf.append(([(d.xyxy(), d.score, d.class_name) for d in out.wbf], gt_list, c))
            
            resp_dets = [d for d in out.per_model.get(c, []) if d.score >= cfg.SCORE_THRESHOLD]
            pairs_solo.append(([(d.xyxy(), d.score, d.class_name) for d in resp_dets], gt_list, c))
            
        all_single.extend(pairs_s)
        all_nms.extend(pairs_nms)
        all_wbf.extend(pairs_wbf)
        all_solo.extend(pairs_solo)
        
        res_s = evaluate_detections(pairs_s)
        res_solo = evaluate_detections(pairs_solo)
        res_nms = evaluate_detections(pairs_nms)
        res_wbf = evaluate_detections(pairs_wbf)
        
        print(f"{cond.upper():10s} | {'Single-Agent YOLOv8':20s} | {res_s.map50*100:6.2f}% | {res_s.precision*100:8.2f}% | {res_s.recall*100:6.2f}% | {res_s.tp:5d} | {res_s.fp:5d}")
        print(f"{cond.upper():10s} | {'Respective Specialist':20s} | {res_solo.map50*100:6.2f}% | {res_solo.precision*100:8.2f}% | {res_solo.recall*100:6.2f}% | {res_solo.tp:5d} | {res_solo.fp:5d}")
        print(f"{cond.upper():10s} | {'Multi-Agent NMS':20s} | {res_nms.map50*100:6.2f}% | {res_nms.precision*100:8.2f}% | {res_nms.recall*100:6.2f}% | {res_nms.tp:5d} | {res_nms.fp:5d}")
        print(f"{cond.upper():10s} | {'Multi-Agent WBF':20s} | {res_wbf.map50*100:6.2f}% | {res_wbf.precision*100:8.2f}% | {res_wbf.recall*100:6.2f}% | {res_wbf.tp:5d} | {res_wbf.fp:5d}")
        print("-" * 75)
        
    res_s_all = evaluate_detections(all_single)
    res_solo_all = evaluate_detections(all_solo)
    res_nms_all = evaluate_detections(all_nms)
    res_wbf_all = evaluate_detections(all_wbf)
    print(f"{'OVERALL':10s} | {'Single-Agent YOLOv8':20s} | {res_s_all.map50*100:6.2f}% | {res_s_all.precision*100:8.2f}% | {res_s_all.recall*100:6.2f}% | {res_s_all.tp:5d} | {res_s_all.fp:5d}")
    print(f"{'OVERALL':10s} | {'Respective Specialist':20s} | {res_solo_all.map50*100:6.2f}% | {res_solo_all.precision*100:8.2f}% | {res_solo_all.recall*100:6.2f}% | {res_solo_all.tp:5d} | {res_solo_all.fp:5d}")
    print(f"{'OVERALL':10s} | {'Multi-Agent NMS':20s} | {res_nms_all.map50*100:6.2f}% | {res_nms_all.precision*100:8.2f}% | {res_nms_all.recall*100:6.2f}% | {res_nms_all.tp:5d} | {res_nms_all.fp:5d}")
    print(f"{'OVERALL':10s} | {'Multi-Agent WBF':20s} | {res_wbf_all.map50*100:6.2f}% | {res_wbf_all.precision*100:8.2f}% | {res_wbf_all.recall*100:6.2f}% | {res_wbf_all.tp:5d} | {res_wbf_all.fp:5d}")

if __name__ == "__main__":
    run_test()
