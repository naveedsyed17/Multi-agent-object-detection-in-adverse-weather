import os
from pathlib import Path
import cv2
import numpy as np
from ensemble_boxes import weighted_boxes_fusion
from ultralytics import YOLO

workspace_root = Path(__file__).resolve().parent
yolo_cfg = workspace_root / "runs" / "yolo_config" / "Ultralytics"
yolo_cfg.mkdir(parents=True, exist_ok=True)
os.environ['YOLO_CONFIG_DIR'] = str(yolo_cfg.parent)

import detection_config as cfg
from detection_core import load_yolo_models, _parse_yolo_boxes
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def sweep_fine_tuning():
    specialists = load_yolo_models()
    generalist = YOLO("yolov8s.pt")
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    for iou_thr in [0.48, 0.52, 0.55]:
        for skip_thr in [0.18, 0.22]:
            for score_cut in [0.25, 0.28]:
                all_wbf, all_nms = [], []
                print(f"\n--- Params: iou_thr={iou_thr}, skip_thr={skip_thr}, score_cut={score_cut} ---")
                for cond in ["fog", "sand"]:
                    imgs = by_cond[cond]
                    pairs_wbf = []
                    
                    for c, p in imgs:
                        img = cv2.imread(str(p))
                        h, w = img.shape[:2]
                        gt = load_ground_truth(label_path_for_image(p), w, h)
                        gt_list = [(b.xyxy(), b.class_name) for b in gt]
                        
                        boxes_list, scores_list, labels_list, weights_list = [], [], [], []
                        
                        # Specialist
                        for mname, model in specialists.items():
                            m_weight = 1.6 if mname == cond else 0.2
                            m_res = model.predict(img, conf=skip_thr, verbose=False)[0]
                            b, raw_s, w_s, lbs, _ = _parse_yolo_boxes(m_res, w, h, m_weight, model.names)
                            if len(b) > 0:
                                boxes_list.append(b)
                                scores_list.append(raw_s)
                                labels_list.append(lbs)
                                weights_list.append(m_weight)
                                
                        # Generalist
                        s_res = generalist.predict(img, conf=skip_thr, verbose=False)[0]
                        g_b, g_s, g_lbs = [], [], []
                        for box in s_res.boxes:
                            cid = int(box.cls[0].item())
                            sc = float(box.conf[0].item())
                            if cid in coco_map:
                                dawn_cid = [k for k, v in cfg.DAWN_LABEL_ID_TO_NAME.items() if v == coco_map[cid]][0]
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                g_b.append([x1/w, y1/h, x2/w, y2/h])
                                g_s.append(sc)
                                g_lbs.append(dawn_cid)
                        if len(g_b) > 0:
                            boxes_list.append(g_b)
                            scores_list.append(g_s)
                            labels_list.append(g_lbs)
                            weights_list.append(1.6)
                            
                        # WBF
                        wbf_preds = []
                        if boxes_list and any(len(b) > 0 for b in boxes_list):
                            wb_b, wb_s, wb_l = weighted_boxes_fusion(
                                boxes_list, scores_list, labels_list,
                                weights=weights_list,
                                iou_thr=iou_thr,
                                skip_box_thr=skip_thr,
                                conf_type="max"
                            )
                            for b, sc, lb in zip(wb_b, wb_s, wb_l):
                                cname = cfg.DAWN_LABEL_ID_TO_NAME.get(int(lb))
                                if cname and sc >= score_cut:
                                    x1, y1, x2, y2 = b[0]*w, b[1]*h, b[2]*w, b[3]*h
                                    wbf_preds.append(((x1, y1, x2, y2), float(sc), cname))
                        pairs_wbf.append((wbf_preds, gt_list, c))
                        
                    res_w = evaluate_detections(pairs_wbf)
                    print(f"  {cond.upper():5s} WBF -> mAP50 = {res_w.map50*100:5.2f}%, Prec = {res_w.precision*100:5.1f}%, Rec = {res_w.recall*100:5.1f}%")

if __name__ == "__main__":
    sweep_fine_tuning()
