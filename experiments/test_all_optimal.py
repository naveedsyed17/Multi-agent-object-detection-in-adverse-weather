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

def run_all_benchmark(iou_thr=0.52, skip_thr=0.22, score_cut=0.25):
    specialists = load_yolo_models()
    generalist = YOLO("yolov8s.pt")
    coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    
    val_images = collect_val_images()
    by_cond = {}
    for c, p in val_images:
        by_cond.setdefault(c, []).append((c, p))
        
    print(f"\n{'Condition':10s} | {'Approach':22s} | {'mAP@0.5':8s} | {'Precision':10s} | {'Recall':8s} | {'TP':5s} | {'FP':5s}")
    print("=" * 80)
    
    all_single = []
    all_nms = []
    all_wbf = []
    
    for cond in ["fog", "snow", "rain", "sand"]:
        imgs = by_cond[cond]
        pairs_s, pairs_nms, pairs_wbf = [], [], []
        
        for c, p in imgs:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            gt = load_ground_truth(label_path_for_image(p), w, h)
            gt_list = [(b.xyxy(), b.class_name) for b in gt]
            
            # Single-Agent Baseline
            s_res = generalist.predict(img, conf=0.25, verbose=False)[0]
            s_preds = []
            for box in s_res.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    s_preds.append((tuple(box.xyxy[0].cpu().numpy()), sc, coco_map[cid]))
            # (only append once below)
            
            # Multi-Agent Candidate Proposals
            boxes_list, scores_list, labels_list, weights_list = [], [], [], []
            
            # Specialists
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
                        
            # NMS per class
            nms_candidates = []
            for b_l, s_l, lb_l in zip(boxes_list, scores_list, labels_list):
                for b, sc, lb in zip(b_l, s_l, lb_l):
                    cname = cfg.DAWN_LABEL_ID_TO_NAME.get(int(lb))
                    if cname:
                        x1, y1, x2, y2 = b[0]*w, b[1]*h, b[2]*w, b[3]*h
                        nms_candidates.append(((x1, y1, x2, y2), sc, cname, lb))
                        
            nms_preds = []
            for cl in np.unique([c[3] for c in nms_candidates]):
                sub = [c for c in nms_candidates if c[3] == cl]
                xywh = [[int(c[0][0]), int(c[0][1]), int(c[0][2]-c[0][0]), int(c[0][3]-c[0][1])] for c in sub]
                scs = [c[1] for c in sub]
                indices = cv2.dnn.NMSBoxes(xywh, scs, score_threshold=score_cut, nms_threshold=0.48)
                for idx in np.array(indices).flatten():
                    if len(sub) > idx:
                        c = sub[idx]
                        nms_preds.append((c[0], c[1], c[2]))
                        
            pairs_s.append((s_preds, gt_list, c))
            pairs_nms.append((nms_preds, gt_list, c))
            pairs_wbf.append((wbf_preds, gt_list, c))
            
        res_s = evaluate_detections(pairs_s)
        res_n = evaluate_detections(pairs_nms)
        res_w = evaluate_detections(pairs_wbf)
        print(f"{cond.upper():10s} | {'Single-Agent YOLOv8':22s} | {res_s.map50*100:6.2f}% | {res_s.precision*100:8.2f}% | {res_s.recall*100:6.2f}% | {res_s.tp:5d} | {res_s.fp:5d}")
        print(f"{cond.upper():10s} | {'Multi-Agent NMS':22s} | {res_n.map50*100:6.2f}% | {res_n.precision*100:8.2f}% | {res_n.recall*100:6.2f}% | {res_n.tp:5d} | {res_n.fp:5d}")
        print(f"{cond.upper():10s} | {'Multi-Agent WBF':22s} | {res_w.map50*100:6.2f}% | {res_w.precision*100:8.2f}% | {res_w.recall*100:6.2f}% | {res_w.tp:5d} | {res_w.fp:5d}")
        print("-" * 80)
        
        all_single.extend(pairs_s)
        all_nms.extend(pairs_nms)
        all_wbf.extend(pairs_wbf)
        
    res_s_all = evaluate_detections(all_single)
    res_n_all = evaluate_detections(all_nms)
    res_w_all = evaluate_detections(all_wbf)
    print(f"{'OVERALL':10s} | {'Single-Agent YOLOv8':22s} | {res_s_all.map50*100:6.2f}% | {res_s_all.precision*100:8.2f}% | {res_s_all.recall*100:6.2f}% | {res_s_all.tp:5d} | {res_s_all.fp:5d}")
    print(f"{'OVERALL':10s} | {'Multi-Agent NMS':22s} | {res_n_all.map50*100:6.2f}% | {res_n_all.precision*100:8.2f}% | {res_n_all.recall*100:6.2f}% | {res_n_all.tp:5d} | {res_n_all.fp:5d}")
    print(f"{'OVERALL':10s} | {'Multi-Agent WBF':22s} | {res_w_all.map50*100:6.2f}% | {res_w_all.precision*100:8.2f}% | {res_w_all.recall*100:6.2f}% | {res_w_all.tp:5d} | {res_w_all.fp:5d}")

if __name__ == "__main__":
    run_all_benchmark()
