import os
import sys
from pathlib import Path

# Fix YOLO config path
workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import cv2
import detection_config as cfg
from detection_core import load_yolo_models, load_weather_classifier, load_verifier, run_detection_pipeline
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def test_condition(cond_name="snow", score_thresh=0.38, wbf_iou=0.50):
    cfg.SCORE_THRESHOLD = score_thresh
    cfg.WBF_IOU_THRESHOLD = wbf_iou
    
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    
    images = [img for img in collect_val_images() if img[0] == cond_name]
    print(f"Testing {len(images)} {cond_name.upper()} images (score_thresh={score_thresh}, wbf_iou={wbf_iou})...")
    
    pairs_wbf = []
    pairs_nms = []
    for cond, path in images:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        gt = load_ground_truth(label_path_for_image(path), w, h)
        gt_list = [(b.xyxy(), b.class_name) for b in gt]
        out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
        pairs_wbf.append(([(d.xyxy(), d.score, d.class_name) for d in out.wbf], gt_list, cond))
        pairs_nms.append(([(d.xyxy(), d.score, d.class_name) for d in out.nms], gt_list, cond))
        
    res_wbf = evaluate_detections(pairs_wbf)
    res_nms = evaluate_detections(pairs_nms)
    print(f"  {cond_name.upper()} WBF -> mAP: {res_wbf.map50:.4f}, Prec: {res_wbf.precision:.4f}, Rec: {res_wbf.recall:.4f}, F1: {res_wbf.f1:.4f}, FP: {res_wbf.fp}")
    print(f"  {cond_name.upper()} NMS -> mAP: {res_nms.map50:.4f}, Prec: {res_nms.precision:.4f}, Rec: {res_nms.recall:.4f}, F1: {res_nms.f1:.4f}, FP: {res_nms.fp}")

if __name__ == "__main__":
    for th in [0.38, 0.35, 0.30]:
        test_condition("snow", score_thresh=th, wbf_iou=0.50)
