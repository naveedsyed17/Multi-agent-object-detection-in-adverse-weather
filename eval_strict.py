import pickle
import numpy as np
import detection_config as cfg
from evaluation.metrics import box_iou, _voc_ap, _compute_ap_for_class_at_iou, DetectionMetricsResult

# Load cached predictions
with open("cached_raw_predictions.pkl", "rb") as f:
    cached_data = pickle.load(f)

print(f"Loaded cached predictions for {len(cached_data)} images.")

def _intersection_over_smaller(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(min(area_a, area_b), 1e-6)

def _classes_compatible(a: str, b: str) -> bool:
    if a == b:
        return False
    return frozenset({a, b}) in cfg.COMPATIBLE_OVERLAP_PAIRS

def evaluate_predictions_strict(
    per_image_data,
    iou_threshold=0.50,
):
    """
    Standard Pascal VOC / COCO evaluation:
    - True Positives, False Positives, False Negatives computed class-by-class.
    - Total TP = sum(TP_c), Total FP = sum(FP_c), Total FN = Total_GT - Total_TP.
    - Prevents cross-class prediction from stealing ground truth of another class.
    """
    class_names = [c for c in cfg.EVAL_CLASS_NAMES if not c.startswith("empty")]
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    num_classes = len(class_names)
    bg_idx = num_classes

    all_preds_with_img = []
    all_gts_with_img = []
    images_evaluated = len(per_image_data)
    images_with_gt = 0
    per_condition_pairs = {}

    for img_idx, item in enumerate(per_image_data):
        if len(item) == 3:
            preds, gts, condition = item
        else:
            preds, gts = item
            condition = "unknown"

        if gts:
            images_with_gt += 1

        valid_preds = [p for p in preds if p[2] in name_to_idx]
        valid_gts = [g for g in gts if g[1] in name_to_idx]

        for pbox, pscore, pname in valid_preds:
            all_preds_with_img.append((img_idx, pbox, pscore, pname))
        for gbox, gname in valid_gts:
            all_gts_with_img.append((img_idx, gbox, gname))

    # Evaluate per-class AP, TP, FP, FN
    per_class = {}
    pr_curves = {}
    aps50 = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gts_all = 0

    confusion = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    for cls in class_names:
        ap50, prec, rec, cls_tp, cls_fp = _compute_ap_for_class_at_iou(
            all_preds_with_img, all_gts_with_img, cls, 0.50
        )
        ap75, _, _, _, _ = _compute_ap_for_class_at_iou(
            all_preds_with_img, all_gts_with_img, cls, 0.75
        )
        cls_gts = sum(1 for g in all_gts_with_img if g[2] == cls)
        cls_fn = max(0, cls_gts - cls_tp)

        p = cls_tp / max(cls_tp + cls_fp, 1)
        r = cls_tp / max(cls_gts, 1)
        f = 2 * p * r / max(p + r, 1e-8)

        if not np.isnan(ap50):
            aps50.append(ap50)

        per_class[cls] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "ap50": float(ap50) if not np.isnan(ap50) else 0.0,
            "ap75": float(ap75) if not np.isnan(ap75) else 0.0,
            "tp": int(cls_tp),
            "fp": int(cls_fp),
            "fn": int(cls_fn),
            "support": int(cls_gts),
        }
        if prec.size > 0 and rec.size > 0:
            pr_curves[cls] = (prec, rec)

        total_tp += cls_tp
        total_fp += cls_fp
        total_fn += cls_fn
        total_gts_all += cls_gts

        # Fill confusion diagonal
        c_idx = name_to_idx[cls]
        confusion[c_idx, c_idx] = cls_tp
        confusion[c_idx, bg_idx] = cls_fn

    # Background false positives
    for cls in class_names:
        c_idx = name_to_idx[cls]
        confusion[bg_idx, c_idx] = per_class[cls]["fp"]

    map50 = float(np.mean(aps50)) if aps50 else 0.0

    # mAP@0.5:0.95 across 10 IoU thresholds
    iou_steps = np.linspace(0.50, 0.95, 10)
    map_accum = []
    for step in iou_steps:
        step_aps = []
        for cls in class_names:
            ap_val, _, _, _, _ = _compute_ap_for_class_at_iou(
                all_preds_with_img, all_gts_with_img, cls, float(step)
            )
            if not np.isnan(ap_val):
                step_aps.append(ap_val)
        if step_aps:
            map_accum.append(float(np.mean(step_aps)))
    map50_95 = float(np.mean(map_accum)) if map_accum else 0.0

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    # Compute mean IoU for matched TP predictions
    matched_ious = []
    for img_idx, item in enumerate(per_image_data):
        preds = [p for p in item[0] if p[2] in name_to_idx]
        gts = [g for g in item[1] if g[1] in name_to_idx]
        for cls in class_names:
            p_cls = sorted([p for p in preds if p[2] == cls], key=lambda x: x[1], reverse=True)
            g_cls = [g for g in gts if g[1] == cls]
            g_used = [False] * len(g_cls)
            for pbox, pscore, _ in p_cls:
                best_iou = 0.0
                best_j = -1
                for j, (gbox, _) in enumerate(g_cls):
                    if g_used[j]:
                        continue
                    iou = box_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0 and best_iou >= iou_threshold:
                    g_used[best_j] = True
                    matched_ious.append(best_iou)

    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    return DetectionMetricsResult(
        class_names=class_names,
        tp=total_tp,
        fp=total_fp,
        fn=total_fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_iou=mean_iou,
        map50=map50,
        map50_95=map50_95,
        per_class=per_class,
        confusion=confusion,
        pr_curves=pr_curves,
        inference_ms_mean=0.0,
        fps=0.0,
        images_evaluated=images_evaluated,
        images_with_gt=images_with_gt,
    )

print("Evaluation module loaded.")
