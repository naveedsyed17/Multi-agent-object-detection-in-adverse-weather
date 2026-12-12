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

def inspect_classes(cond="fog", model_path="models/fog_model.pt"):
    model = YOLO(model_path)
    val_images = [p for c, p in collect_val_images() if c == cond]
    print(f"Model names in {model_path}: {model.names}")
    
    # Class-wise stats
    gt_class_counts = {}
    pred_class_counts = {}
    pairs = []
    
    for p in val_images:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_ground_truth(label_path_for_image(p), w, h)
        gt_list = [(b.xyxy(), b.class_name) for b in gt]
        for b in gt:
            gt_class_counts[b.class_name] = gt_class_counts.get(b.class_name, 0) + 1
            
        res = model.predict(img, conf=0.25, verbose=False)[0]
        preds = []
        for box in res.boxes:
            cid = int(box.cls[0].item())
            sc = float(box.conf[0].item())
            # How does the model map class id?
            cname = cfg.class_id_to_name(cid, model.names)
            if cname:
                pred_class_counts[cname] = pred_class_counts.get(cname, 0) + 1
                preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, cname))
        pairs.append((preds, gt_list, cond))
        
    metrics = evaluate_detections(pairs)
    print(f"\nCondition: {cond.upper()} with {model_path}")
    print(f"Overall mAP50: {metrics.map50:.4f}, Prec: {metrics.precision:.4f}, Rec: {metrics.recall:.4f}, TP: {metrics.tp}, FP: {metrics.fp}, FN: {metrics.fn}")
    print("\nGT Class Counts:", gt_class_counts)
    print("Pred Class Counts:", pred_class_counts)
    print("\nPer-class AP50:")
    for cname, pdict in metrics.per_class.items():
        print(f"  {cname:12s}: AP50={pdict['ap50']:.4f}, Prec={pdict['precision']:.4f}, Rec={pdict['recall']:.4f}, Support={pdict['support']}")

if __name__ == "__main__":
    inspect_classes("fog", "models/fog_model.pt")
    inspect_classes("snow", "models/snow_model.pt")
    inspect_classes("sand", "models/sand_model.pt")
    inspect_classes("rain", "models/rain_streaks.pt")
