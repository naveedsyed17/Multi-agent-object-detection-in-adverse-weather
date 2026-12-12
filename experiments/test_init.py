import os
from pathlib import Path
import cv2
from ultralytics import YOLO

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import detection_config as cfg
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def evaluate_init():
    m = YOLO("models/yolov8s_dawn_init.pt")
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    for cond in ["snow", "fog", "sand", "rain"]:
        imgs = by_cond[cond]
        pairs = []
        for c, p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_ground_truth(label_path_for_image(p), w, h)
            gt_list = [(b.xyxy(), b.class_name) for b in gt]
            
            res = m.predict(img, conf=0.25, verbose=False)[0]
            preds = []
            for box in res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                cname = cfg.class_id_to_name(cid, m.names)
                if cname:
                    preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, cname))
            pairs.append((preds, gt_list, cond))
            
        metrics = evaluate_detections(pairs)
        print(f"[{cond.upper()}] yolov8s_dawn_init -> mAP50 = {metrics.map50*100:.2f}%, Prec = {metrics.precision*100:.2f}%, Rec = {metrics.recall*100:.2f}%, TP = {metrics.tp}, FP = {metrics.fp}")

if __name__ == "__main__":
    evaluate_init()
