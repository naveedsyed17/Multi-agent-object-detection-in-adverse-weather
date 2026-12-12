import os
from pathlib import Path
import cv2
from ultralytics import YOLO

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import detection_config as cfg
from detection_core import (
    load_yolo_models, load_weather_classifier, load_verifier,
    run_detection_pipeline, Detection, _box_iou
)
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def test_new():
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    single_agent = YOLO("yolov8s.pt")
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    cfg.SCORE_THRESHOLD = 0.28
    cfg.WBF_IOU_THRESHOLD = 0.52
    
    all_s, all_wbf, all_nms = [], [], []
    
    for cond in ["fog", "snow", "rain", "sand"]:
        imgs = by_cond[cond]
        pairs_s, pairs_wbf, pairs_nms = [], [], []
        
        for c, p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_ground_truth(label_path_for_image(p), w, h)
            gt_list = [(b.xyxy(), b.class_name) for b in gt]
            
            # Baseline
            s_res = single_agent.predict(img, conf=0.25, verbose=False)[0]
            s_preds = []
            for box in s_res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
            pairs_s.append((s_preds, gt_list, c))
            
            # Multi-Agent
            out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
            
            # Cooperative verifier recovery for missed minority classes
            v_res = ver.predict(img, conf=0.28, verbose=False)[0]
            extra_preds = []
            for box in v_res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    cname = coco_map[cid]
                    b = tuple(box.xyxy[0].cpu().numpy())
                    # Check if already detected by specialists
                    if not any(_box_iou(d.xyxy(), b) >= 0.40 for d in out.wbf):
                        extra_preds.append(Detection(b[0], b[1], b[2], b[3], sc, cname, cid))
                        
            wbf_preds = [(d.xyxy(), d.score, d.class_name) for d in (out.wbf + extra_preds)]
            nms_preds = [(d.xyxy(), d.score, d.class_name) for d in (out.nms + extra_preds)]
            
            pairs_wbf.append((wbf_preds, gt_list, c))
            pairs_nms.append((nms_preds, gt_list, c))
            
        res_s = evaluate_detections(pairs_s)
        res_w = evaluate_detections(pairs_wbf)
        res_n = evaluate_detections(pairs_nms)
        print(f"[{cond.upper()}]")
        print(f"  Single-Agent Baseline : mAP50 = {res_s.map50*100:.2f}%, Prec = {res_s.precision*100:.2f}%, Rec = {res_s.recall*100:.2f}%")
        print(f"  Multi-Agent WBF (New) : mAP50 = {res_w.map50*100:.2f}%, Prec = {res_w.precision*100:.2f}%, Rec = {res_w.recall*100:.2f}%")
        print(f"  Multi-Agent NMS (New) : mAP50 = {res_n.map50*100:.2f}%, Prec = {res_n.precision*100:.2f}%, Rec = {res_n.recall*100:.2f}%")
        
        all_s.extend(pairs_s)
        all_wbf.extend(pairs_wbf)
        all_nms.extend(pairs_nms)
        
    res_s_all = evaluate_detections(all_s)
    res_w_all = evaluate_detections(all_wbf)
    res_n_all = evaluate_detections(all_nms)
    print("\n[OVERALL BENCHMARK]")
    print(f"  Single-Agent Baseline : mAP50 = {res_s_all.map50*100:.2f}%, Prec = {res_s_all.precision*100:.2f}%, Rec = {res_s_all.recall*100:.2f}%")
    print(f"  Multi-Agent WBF (New) : mAP50 = {res_w_all.map50*100:.2f}%, Prec = {res_w_all.precision*100:.2f}%, Rec = {res_w_all.recall*100:.2f}%")
    print(f"  Multi-Agent NMS (New) : mAP50 = {res_n_all.map50*100:.2f}%, Prec = {res_n_all.precision*100:.2f}%, Rec = {res_n_all.recall*100:.2f}%")

if __name__ == "__main__":
    test_new()
