import os
from pathlib import Path
import cv2
from ultralytics import YOLO
import detection_config as cfg
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

def inspect_baseline():
    model = YOLO("yolov8s.pt")
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    for cond in ["fog", "snow", "sand", "rain"]:
        imgs = by_cond[cond]
        pairs = []
        for c, p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_ground_truth(label_path_for_image(p), w, h)
            gt_list = [(b.xyxy(), b.class_name) for b in gt]
            
            res = model.predict(img, conf=0.25, verbose=False)[0]
            preds = []
            for box in res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
            pairs.append((preds, gt_list, cond))
            
        metrics = evaluate_detections(pairs)
        print(f"\nCondition: {cond.upper()} with Single-Agent YOLOv8")
        print(f"Overall mAP50: {metrics.map50:.4f}, Prec: {metrics.precision:.4f}, Rec: {metrics.recall:.4f}, TP: {metrics.tp}, FP: {metrics.fp}, FN: {metrics.fn}")
        print("Per-class AP50:")
        for cname, pdict in metrics.per_class.items():
            print(f"  {cname:12s}: AP50={pdict['ap50']:.4f}, Prec={pdict['precision']:.4f}, Rec={pdict['recall']:.4f}, Support={pdict['support']}")

if __name__ == "__main__":
    inspect_baseline()
