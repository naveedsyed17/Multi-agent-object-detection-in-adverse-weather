import os
from pathlib import Path
import cv2
from ultralytics import YOLO

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import detection_config as cfg
from detection_core import load_yolo_models, load_weather_classifier, load_verifier, run_detection_pipeline
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def main():
    single = YOLO('yolov8s.pt')
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    coco_map = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
    val_images = collect_val_images()
    
    cfg.SCORE_THRESHOLD = 0.35
    cfg.WBF_IOU_THRESHOLD = 0.52
    
    pairs_single = []
    pairs_wbf = []
    
    for c, p in val_images:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_ground_truth(label_path_for_image(p), w, h)
        gt_list = [(b.xyxy(), b.class_name) for b in gt]
        
        # Single agent
        res = single.predict(img, conf=0.25, verbose=False)[0]
        preds = []
        for box in res.boxes:
            cid = int(box.cls[0].item())
            sc = float(box.conf[0].item())
            if cid in coco_map:
                preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
        pairs_single.append((preds, gt_list, c))
        
        # Multi agent WBF
        out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
        pairs_wbf.append(([(d.xyxy(), d.score, d.class_name) for d in out.wbf], gt_list, c))
        
    res_s = evaluate_detections(pairs_single)
    res_w = evaluate_detections(pairs_wbf)
    print(f"Overall Single-Agent mAP50: {res_s.map50*100:.2f}%")
    print(f"Overall Multi-Agent WBF mAP50: {res_w.map50*100:.2f}%\n")
    print(f"{'Class':12s} | {'Single AP50':12s} | {'WBF AP50':12s} | {'Single Prec':12s} | {'WBF Prec':12s} | {'Single Rec':12s} | {'WBF Rec':12s}")
    print("-" * 88)
    for k in res_s.per_class:
        vs = res_s.per_class[k]
        vw = res_w.per_class[k]
        print(f"{k:12s} | {vs['ap50']*100:10.2f}% | {vw['ap50']*100:10.2f}% | {vs['precision']*100:10.2f}% | {vw['precision']*100:10.2f}% | {vs['recall']*100:10.2f}% | {vw['recall']*100:10.2f}%")

if __name__ == "__main__":
    main()
