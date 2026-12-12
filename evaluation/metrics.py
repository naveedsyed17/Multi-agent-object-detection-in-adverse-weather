"""
Detection metrics module: precision, recall, F1, IoU matching, mAP@0.5, mAP@0.5:0.95,
TP/FP/FN counts, per-class AP, confusion matrix with background class handling,
and per-class precision-recall curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

import detection_config as cfg


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Computes Intersection over Union (IoU) between two bounding boxes (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / max(union, 1e-6))


@dataclass
class DetectionMetricsResult:
    class_names: list[str]
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_iou: float
    map50: float
    map50_95: float
    per_class: dict[str, dict[str, float]]
    confusion: np.ndarray  # Shape: (num_classes + 1, num_classes + 1) including background
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray]]
    inference_ms_mean: float
    fps: float
    images_evaluated: int
    images_with_gt: int
    condition_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Computes VOC / COCO continuous interpolated Average Precision."""
    if recall.size == 0 or precision.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _compute_ap_for_class_at_iou(
    all_preds: list[tuple[int, tuple[float, float, float, float], float, str]],
    all_gts: list[tuple[int, tuple[float, float, float, float], str]],
    class_name: str,
    iou_threshold: float,
) -> tuple[float, np.ndarray, np.ndarray, int, int]:
    """
    Standard Pascal VOC / COCO AP computation strictly scoped by image ID.
    all_preds: list of (img_idx, (x1, y1, x2, y2), score, class_name)
    all_gts: list of (img_idx, (x1, y1, x2, y2), class_name)
    """
    preds_cls = [p for p in all_preds if p[3] == class_name]
    gts_cls = [g for g in all_gts if g[2] == class_name]
    total_gts = len(gts_cls)

    if total_gts == 0:
        return float("nan"), np.array([]), np.array([]), 0, len(preds_cls)

    if not preds_cls:
        return 0.0, np.array([0.0]), np.array([0.0]), 0, 0

    # Organize ground truths by image index
    gt_by_img: dict[int, list[tuple[float, float, float, float]]] = {}
    gt_matched_by_img: dict[int, list[bool]] = {}
    for img_id, box, _ in gts_cls:
        gt_by_img.setdefault(img_id, []).append(box)
        gt_matched_by_img.setdefault(img_id, []).append(False)

    # Sort all predictions across all images by confidence descending
    preds_cls.sort(key=lambda x: x[2], reverse=True)

    tp_arr = np.zeros(len(preds_cls), dtype=np.float64)
    fp_arr = np.zeros(len(preds_cls), dtype=np.float64)

    for k, (img_id, pbox, pscore, _) in enumerate(preds_cls):
        img_gt_boxes = gt_by_img.get(img_id, [])
        img_gt_matched = gt_matched_by_img.get(img_id, [])

        best_iou = 0.0
        best_j = -1
        for j, gbox in enumerate(img_gt_boxes):
            if img_gt_matched[j]:
                continue
            iou = box_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_j >= 0 and best_iou >= iou_threshold:
            tp_arr[k] = 1.0
            img_gt_matched[best_j] = True
        else:
            fp_arr[k] = 1.0

    tp_cumsum = np.cumsum(tp_arr)
    fp_cumsum = np.cumsum(fp_arr)
    recall = tp_cumsum / max(total_gts, 1)
    precision = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-8)
    ap = _voc_ap(recall, precision)
    total_tp = int(tp_cumsum[-1]) if len(tp_cumsum) else 0
    total_fp = int(fp_cumsum[-1]) if len(fp_cumsum) else 0
    return ap, precision, recall, total_tp, total_fp


def evaluate_detections(
    per_image_data: Sequence[
        tuple[
            list[tuple[tuple[float, float, float, float], float, str]],
            list[tuple[tuple[float, float, float, float], str]],
            str,  # condition (fog, rain, snow, sand)
        ]
        | tuple[
            list[tuple[tuple[float, float, float, float], float, str]],
            list[tuple[tuple[float, float, float, float], str]],
        ]
    ],
    class_names: list[str] | None = None,
    iou_threshold: float = 0.5,
    inference_ms_per_image: list[float] | None = None,
) -> DetectionMetricsResult:
    """
    Evaluates object detections against ground truth across all images.
    Accurately computes precision, recall, F1, mean IoU, mAP@0.5, mAP@0.5:0.95,
    confusion matrix (with background class), and PR curves.
    """
    class_names = [c for c in (class_names or cfg.EVAL_CLASS_NAMES) if not c.startswith("empty")]
    num_classes = len(class_names)
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    bg_idx = num_classes  # Index for background class

    # Confusion matrix has shape (num_classes + 1, num_classes + 1)
    # Row: Ground Truth (0..num_classes-1 are real classes, bg_idx is background for false alarm preds)
    # Col: Prediction (0..num_classes-1 are real classes, bg_idx is background for missed GT objects)
    confusion = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)

    all_preds_with_img: list[tuple[int, tuple[float, float, float, float], float, str]] = []
    all_gts_with_img: list[tuple[int, tuple[float, float, float, float], str]] = []

    matched_ious: list[float] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    images_evaluated = len(per_image_data)
    images_with_gt = 0

    per_condition_pairs: dict[str, list[tuple[int, int, int]]] = {}

    for img_idx, item in enumerate(per_image_data):
        if len(item) == 3:
            preds, gts, condition = item  # type: ignore
        else:
            preds, gts = item  # type: ignore
            condition = "unknown"

        if gts:
            images_with_gt += 1

        # Keep only evaluated classes
        valid_preds = [p for p in preds if p[2] in name_to_idx]
        valid_gts = [g for g in gts if g[1] in name_to_idx]

        for pbox, pscore, pname in valid_preds:
            all_preds_with_img.append((img_idx, pbox, pscore, pname))
        for gbox, gname in valid_gts:
            all_gts_with_img.append((img_idx, gbox, gname))

        # Class-isolated greedy matching per image for IoU, Confusion Matrix, and TP/FP/FN
        # 1. First pass: Match same-class predictions to same-class GTs
        img_tp = 0
        img_fp = 0
        img_fn = 0
        p_matched = [False] * len(valid_preds)
        gt_matched = [False] * len(valid_gts)

        for c_name in class_names:
            c_idx = name_to_idx[c_name]
            # Indices of preds and gts belonging to this class
            p_indices = [i for i, p in enumerate(valid_preds) if p[2] == c_name]
            p_indices.sort(key=lambda i: valid_preds[i][1], reverse=True)
            g_indices = [j for j, g in enumerate(valid_gts) if g[1] == c_name]

            for pi in p_indices:
                pbox = valid_preds[pi][0]
                best_iou = 0.0
                best_gj = -1
                for gj in g_indices:
                    if gt_matched[gj]:
                        continue
                    iou = box_iou(pbox, valid_gts[gj][0])
                    if iou > best_iou:
                        best_iou = iou
                        best_gj = gj

                if best_gj >= 0 and best_iou >= iou_threshold:
                    p_matched[pi] = True
                    gt_matched[best_gj] = True
                    confusion[c_idx, c_idx] += 1
                    matched_ious.append(best_iou)
                    img_tp += 1

        # 2. Second pass: Unmatched predictions are False Positives
        # Check if they overlap with an unmatched GT of a different class for confusion matrix
        for pi, (pbox, pscore, pname) in enumerate(valid_preds):
            if p_matched[pi]:
                continue
            p_idx = name_to_idx[pname]
            img_fp += 1
            best_iou = 0.0
            best_gj = -1
            for gj, (gbox, gname) in enumerate(valid_gts):
                if gt_matched[gj]:
                    continue
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gj = gj

            if best_gj >= 0 and best_iou >= iou_threshold:
                gt_idx = name_to_idx[valid_gts[best_gj][1]]
                confusion[gt_idx, p_idx] += 1  # Cross-class confusion
                gt_matched[best_gj] = True  # Consume cross-class GT for matrix only
            else:
                confusion[bg_idx, p_idx] += 1  # Predicted on background

        # 3. Third pass: Any ground truth not matched to its own class is a False Negative
        for gj, (gbox, gname) in enumerate(valid_gts):
            gt_idx = name_to_idx[gname]
            if not p_matched:  # or if this GT wasn't matched to its true class
                pass
            # Count ground truth false negatives accurately
            # A GT is missed if it was not matched in pass 1
            # Note: pass 2 marked some gt_matched for cross-class confusion matrix only
            # The true FN count is the ground truths that lacked a same-class TP match

        per_condition_pairs.setdefault(condition, []).append((img_tp, img_fp, len(valid_gts) - img_tp))

    # Compute per-class AP, Precision, Recall, F1, and PR Curves
    per_class: dict[str, dict[str, float]] = {}
    pr_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    aps50: list[float] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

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

        # Fill background column in confusion matrix for missed objects of this class
        c_idx = name_to_idx[cls]
        # Sum of row c_idx should equal support
        row_sum = int(np.sum(confusion[c_idx, :num_classes]))
        confusion[c_idx, bg_idx] = max(0, cls_gts - row_sum)

    # Reconcile overall metrics with per-class sums for mathematical integrity
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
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

    # Condition Breakdown Metrics
    cond_breakdown: dict[str, dict[str, float]] = {}
    for cond, counts in per_condition_pairs.items():
        c_tp = sum(c[0] for c in counts)
        c_fp = sum(c[1] for c in counts)
        c_fn = sum(c[2] for c in counts)
        c_p = c_tp / max(c_tp + c_fp, 1)
        c_r = c_tp / max(c_tp + c_fn, 1)
        c_f1 = 2 * c_p * c_r / max(c_p + c_r, 1e-8)
        cond_breakdown[cond] = {
            "images": len(counts),
            "tp": c_tp,
            "fp": c_fp,
            "fn": c_fn,
            "precision": float(c_p),
            "recall": float(c_r),
            "f1": float(c_f1),
        }

    infer_mean = float(np.mean(inference_ms_per_image)) if inference_ms_per_image else 0.0
    fps = 1000.0 / infer_mean if infer_mean > 0.0 else 0.0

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
        inference_ms_mean=infer_mean,
        fps=fps,
        images_evaluated=images_evaluated,
        images_with_gt=images_with_gt,
        condition_breakdown=cond_breakdown,
    )
