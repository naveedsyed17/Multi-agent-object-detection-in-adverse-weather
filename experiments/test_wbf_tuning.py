import os
from pathlib import Path
import cv2
from ensemble_boxes import weighted_boxes_fusion
from ultralytics import YOLO

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import detection_config as cfg
from detection_core import load_yolo_models, load_weather_classifier, load_verifier, run_detection_pipeline
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def test_tuning():
    models = load_yolo_models()
    wm, dev = load_weather_classifier()
    ver = load_verifier()
    single_agent = YOLO("yolov8s.pt")
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    val_images = collect_val_images()
    fog_imgs = [p for c, p in val_images if c == "fog"]
    
    # Baseline on Fog
    pairs_s = []
    for p in fog_imgs:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        gt = load_ground_truth(label_path_for_image(p), w, h)
        gt_list = [(b.xyxy(), b.class_name) for b in gt]
        s_res = single_agent.predict(img, conf=0.25, verbose=False)[0]
        s_preds = []
        for box in s_res.boxes:
            cid = int(box.cls[0].item())
            sc = float(box.conf[0].item())
            if cid in coco_map:
                s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
        pairs_s.append((s_preds, gt_list, "fog"))
    res_s = evaluate_detections(pairs_s)
    print(f"Fog Baseline: mAP50 = {res_s.map50*100:.2f}%, Prec = {res_s.precision*100:.2f}%, Rec = {res_s.recall*100:.2f}%, FP = {res_s.fp}")
    
    for conf_type in ["max", "avg"]:
        for score_th in [0.35, 0.38, 0.42, 0.45]:
            cfg.WBF_CONF_TYPE = conf_type
            cfg.SCORE_THRESHOLD = score_th
            cfg.SPECIALIST_BOOST = 1.60
            cfg.NON_SPECIALIST_WEIGHT = 0.50
            
            pairs_wbf = []
            for p in fog_imgs:
                img = cv2.imread(str(p))
                h, w = img.shape[:2]
                gt = load_ground_truth(label_path_for_image(p), w, h)
                gt_list = [(b.xyxy(), b.class_name) for b in gt]
                out = run_detection_pipeline(img, models, wm, dev, verifier=ver)
                pairs_wbf.append(([(d.xyxy(), d.score, d.class_name) for d in out.wbf], gt_list, "fog"))
                
            res = evaluate_detections(pairs_wbf)
            print(f"conf_type={conf_type:4s}, score_th={score_th:.2f} -> mAP50 = {res.map50*100:.2f}%, Prec = {res.precision*100:.2f}%, Rec = {res.recall*100:.2f}%, FP = {res.fp}")

if __name__ == "__main__":
    test_tuning()
