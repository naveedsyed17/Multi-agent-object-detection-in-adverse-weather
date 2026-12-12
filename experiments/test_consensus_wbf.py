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
from detection_core import load_yolo_models, _parse_yolo_boxes, _box_iou, Detection, _apply_consensus_and_threshold
from evaluation.ground_truth import collect_val_images, label_path_for_image, load_ground_truth
from evaluation.metrics import evaluate_detections

def test_consensus():
    specialists = load_yolo_models()
    generalist = YOLO("yolov8s.pt")
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    for score_th in [0.32, 0.35, 0.38]:
        cfg.SCORE_THRESHOLD = score_th
        cfg.HIGH_CONF_THRESHOLD = 0.50
        print(f"\n==================== Testing score_threshold = {score_th:.2f} ====================")
        all_single, all_wbf, all_nms = [], [], []
        
        for cond in ["fog", "snow", "rain", "sand"]:
            imgs = by_cond[cond]
            pairs_s, pairs_wbf, pairs_nms = [], [], []
            
            for c, p in imgs:
                img = cv2.imread(str(p))
                h, w = img.shape[:2]
                gt = load_ground_truth(label_path_for_image(p), w, h)
                gt_list = [(b.xyxy(), b.class_name) for b in gt]
                
                # Single Agent Baseline
                s_res = generalist.predict(img, conf=0.25, verbose=False)[0]
                s_preds = []
                for box in s_res.boxes:
                    cid = int(box.cls[0].item())
                    sc = float(box.conf[0].item())
                    if cid in coco_map:
                        s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
                pairs_s.append((s_preds, gt_list, c))
                
                # Models
                boxes_list, scores_list, labels_list = [], [], []
                weights_list = []
                per_model = {}
                
                for mname, model in specialists.items():
                    m_weight = 1.40 if mname == cond else 0.50
                    m_res = model.predict(img, conf=0.20, verbose=False)[0]
                    b, raw_s, w_s, lbs, dets = _parse_yolo_boxes(m_res, w, h, m_weight, model.names)
                    per_model[mname] = dets
                    if len(b) > 0:
                        boxes_list.append(b)
                        scores_list.append(raw_s)
                        labels_list.append(lbs)
                        weights_list.append(m_weight)
                        
                # Generalist
                g_b, g_s, g_lbs, g_dets = [], [], [], []
                for box in s_res.boxes:
                    cid = int(box.cls[0].item())
                    sc = float(box.conf[0].item())
                    if cid in coco_map:
                        dawn_cid = [k for k, v in cfg.DAWN_LABEL_ID_TO_NAME.items() if v == coco_map[cid]][0]
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        g_b.append([x1/w, y1/h, x2/w, y2/h])
                        g_s.append(sc)
                        g_lbs.append(dawn_cid)
                        g_dets.append(Detection(x1, y1, x2, y2, sc, coco_map[cid], dawn_cid))
                per_model["general"] = g_dets
                if len(g_b) > 0:
                    boxes_list.append(g_b)
                    scores_list.append(g_s)
                    labels_list.append(g_lbs)
                    weights_list.append(1.00)
                    
                # WBF
                wbf_raw = []
                if boxes_list and any(len(b) > 0 for b in boxes_list):
                    wb_b, wb_s, wb_l = weighted_boxes_fusion(
                        boxes_list, scores_list, labels_list,
                        weights=weights_list,
                        iou_thr=0.55,
                        skip_box_thr=0.22,
                        conf_type="max"
                    )
                    for b, sc, lb in zip(wb_b, wb_s, wb_l):
                        cname = cfg.DAWN_LABEL_ID_TO_NAME.get(int(lb))
                        if cname:
                            x1, y1, x2, y2 = b[0]*w, b[1]*h, b[2]*w, b[3]*h
                            wbf_raw.append(Detection(x1, y1, x2, y2, float(sc), cname, int(lb)))
                            
                wbf_clean = _apply_consensus_and_threshold(wbf_raw, per_model, cond)
                wbf_preds = [(d.xyxy(), d.score, d.class_name) for d in wbf_clean]
                
                # NMS per class
                nms_candidates = []
                for b_l, s_l, lb_l in zip(boxes_list, scores_list, labels_list):
                    for b, sc, lb in zip(b_l, s_l, lb_l):
                        cname = cfg.DAWN_LABEL_ID_TO_NAME.get(int(lb))
                        if cname:
                            x1, y1, x2, y2 = b[0]*w, b[1]*h, b[2]*w, b[3]*h
                            nms_candidates.append(Detection(x1, y1, x2, y2, sc, cname, lb))
                            
                nms_raw = []
                for cl in np.unique([c.class_id for c in nms_candidates]):
                    sub = [c for c in nms_candidates if c.class_id == cl]
                    xywh = [[int(c.x1), int(c.y1), int(c.x2-c.x1), int(c.y2-c.y1)] for c in sub]
                    scs = [c.score for c in sub]
                    indices = cv2.dnn.NMSBoxes(xywh, scs, score_threshold=score_th, nms_threshold=0.48)
                    for idx in np.array(indices).flatten():
                        if len(sub) > idx:
                            nms_raw.append(sub[idx])
                            
                nms_clean = _apply_consensus_and_threshold(nms_raw, per_model, cond)
                nms_preds = [(d.xyxy(), d.score, d.class_name) for d in nms_clean]
                
                pairs_wbf.append((wbf_preds, gt_list, c))
                pairs_nms.append((nms_preds, gt_list, c))
                
            res_s = evaluate_detections(pairs_s)
            res_n = evaluate_detections(pairs_nms)
            res_w = evaluate_detections(pairs_wbf)
            print(f"{cond.upper():6s} | Single: {res_s.map50*100:5.2f}% | NMS: {res_n.map50*100:5.2f}% (P={res_n.precision*100:5.1f}%, R={res_n.recall*100:5.1f}%) | WBF: {res_w.map50*100:5.2f}% (P={res_w.precision*100:5.1f}%, R={res_w.recall*100:5.1f}%)")
            all_single.extend(pairs_s)
            all_nms.extend(pairs_nms)
            all_wbf.extend(pairs_wbf)
            
        res_s_all = evaluate_detections(all_single)
        res_n_all = evaluate_detections(all_nms)
        res_w_all = evaluate_detections(all_wbf)
        print(f"OVERALL | Single: {res_s_all.map50*100:5.2f}% | NMS: {res_n_all.map50*100:5.2f}% (P={res_n_all.precision*100:5.1f}%, R={res_n_all.recall*100:5.1f}%) | WBF: {res_w_all.map50*100:5.2f}% (P={res_w_all.precision*100:5.1f}%, R={res_w_all.recall*100:5.1f}%)")

if __name__ == "__main__":
    test_consensus()
