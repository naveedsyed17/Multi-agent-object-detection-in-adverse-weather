"""
Core multi-agent detection: weather weighting, parallel YOLO inference, NMS / WBF aggregation.
Used by bounding_box_aggregation.py and the evaluation suite.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from ensemble_boxes import weighted_boxes_fusion
from ultralytics import YOLO

import detection_config as cfg


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_name: str
    class_id: int = -1
    supporting_models: int = 1
    detected_by_specialist: bool = False

    def xyxy(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def aspect_ratio(self) -> float:
        h = max(1e-6, self.y2 - self.y1)
        w = max(0.0, self.x2 - self.x1)
        return w / h


@dataclass
class ModelOutput:
    weather: str
    weather_probs: np.ndarray
    model_weights: dict[str, float]
    per_model: dict[str, list[Detection]] = field(default_factory=dict)
    nms: list[Detection] = field(default_factory=list)
    wbf: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    aggregation_nms_ms: float = 0.0
    aggregation_wbf_ms: float = 0.0


def _classes_compatible(a: str, b: str) -> bool:
    """True when two different classes are allowed to occupy the same region (e.g. rider + bike)."""
    if a == b:
        return False
    pair = frozenset({a, b})
    return pair in cfg.COMPATIBLE_OVERLAP_PAIRS


def _intersection_over_smaller(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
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


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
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
    return inter / max(area_a + area_b - inter, 1e-6)


def compute_weather_weights(probs: np.ndarray, predicted_label: str | None = None) -> dict[str, float]:
    """
    Weighting from classifier probabilities.
    Boosts the identified weather specialist (SPECIALIST_BOOST) while keeping
    non-specialists at calibrated weight (NON_SPECIALIST_WEIGHT).
    """
    if predicted_label is None:
        idx = int(np.argmax(probs))
        predicted_label = cfg.WEATHER_LABELS[idx] if idx < len(cfg.WEATHER_LABELS) else cfg.WEATHER_LABELS[0]
    weights = {}
    for name in cfg.WEATHER_LABELS:
        weights[name] = float(cfg.SPECIALIST_BOOST if name == predicted_label else cfg.NON_SPECIALIST_WEIGHT)
    return weights


def _weather_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_yolo_models(paths: dict[str, str] | None = None) -> dict[str, YOLO]:
    paths = paths or cfg.YOLO_MODEL_PATHS
    models: dict[str, YOLO] = {}
    for name, path in paths.items():
        if os.path.exists(path):
            models[name] = YOLO(path)
    return models


def load_weather_classifier(device: torch.device | None = None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = cfg.WEATHER_MODEL_PATH
    if not os.path.exists(path):
        path = cfg.WEATHER_MODEL_FALLBACK
    if not os.path.exists(path):
        raise FileNotFoundError("Weather classifier weights not found under models/")
    model = torch.load(path, map_location=device, weights_only=False)
    model = model.to(device)
    model.eval()
    return model, device


def load_verifier() -> YOLO | None:
    for path in cfg.VERIFIER_CANDIDATES:
        if os.path.exists(path):
            try:
                return YOLO(path)
            except Exception:
                pass
    return None


def predict_weather(image_bgr: np.ndarray, weather_model, device: torch.device) -> tuple[str, np.ndarray]:
    transform = _weather_transform()
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    tensor = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = weather_model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    cls = int(probs.argmax())
    label = cfg.WEATHER_LABELS[cls] if cls < len(cfg.WEATHER_LABELS) else cfg.WEATHER_LABELS[0]
    return label, probs


def _verifier_votes(
    box_coords: tuple[float, float, float, float],
    verifier_results: Any,
    allowed: set[str],
    min_iou: float | None = None,
) -> dict[str, float]:
    """Sum of IoU * confidence for overlapping verifier boxes in `allowed` classes."""
    votes: dict[str, float] = {name: 0.0 for name in allowed}
    if verifier_results is None:
        return votes
    threshold_iou = min_iou if min_iou is not None else cfg.VERIFIER_MIN_IOU
    v_map = {
        "car": "car",
        "truck": "truck",
        "bus": "bus",
        "motorcycle": "motorcycle",
        "bicycle": "bicycle",
        "person": "person",
        "pedestrian": "person",
        "rider": "person",
    }
    for vb in verifier_results.boxes:
        conf = float(vb.conf[0])
        if conf < cfg.VERIFIER_CONF:
            continue
        v_raw = verifier_results.names[int(vb.cls[0])]
        v_cls = v_map.get(v_raw)
        if v_cls not in allowed:
            continue
        vx1, vy1, vx2, vy2 = vb.xyxy[0].cpu().numpy()
        iou = _box_iou(box_coords, (float(vx1), float(vy1), float(vx2), float(vy2)))
        if iou >= threshold_iou:
            votes[v_cls] += iou * conf
    return votes


def _vehicle_geometry_hint(det: Detection, img_h: int, img_w: int) -> str | None:
    """Size and shape prior: tall, high-volume boxes lean truck/bus; compact wide boxes lean car."""
    h = max(1.0, det.y2 - det.y1)
    w = max(1.0, det.x2 - det.x1)
    rel_h = h / max(img_h, 1)
    rel_area = (w * h) / max(img_w * img_h, 1)
    aspect = w / h  # width / height

    # Trucks and buses in DAWN are significantly taller and occupy larger vertical profile
    # Must have aspect >= 0.70 to avoid confusing tall pedestrian silhouettes with trucks
    if aspect >= 0.70 and ((rel_h >= 0.20 and aspect <= 1.40) or rel_area >= 0.055):
        return "truck"
    # Cars have a lower profile and wider aspect ratio
    if rel_h <= 0.16 and aspect >= 1.10 and rel_area <= 0.030:
        return "car"
    return None


def refine_label(
    box_coords: tuple[float, float, float, float],
    default_label: str,
    verifier_results: Any,
    img_h: int = 1,
    img_w: int = 1,
    det: Detection | None = None,
) -> str:
    """
    Resolve subclasses without collapsing nested objects.
    Person/motorcycle/bicycle stay in their family. Car/truck/bus are scored
    from overlapping COCO boxes plus a size prior.
    """
    if default_label in cfg.RIDER_CLASSES:
        if verifier_results is not None:
            allowed = set(cfg.RIDER_CLASSES)
            votes = _verifier_votes(box_coords, verifier_results, allowed, min_iou=cfg.RIDER_IOU)
            best = max(votes, key=votes.get)
            # Never turn a motorcycle into a person (or the reverse) just because the rider overlaps.
            if default_label == "person":
                return "person"
            if default_label in ("motorcycle", "bicycle"):
                if votes[default_label] >= votes.get("person", 0) * 0.5:
                    return default_label
                if votes[best] > 0 and best in ("motorcycle", "bicycle"):
                    return best
        return default_label

    if default_label in cfg.VEHICLE_CLASSES:
        geo = _vehicle_geometry_hint(det, img_h, img_w) if det is not None else None
        if verifier_results is not None:
            allowed = set(cfg.VEHICLE_CLASSES)
            votes = _verifier_votes(box_coords, verifier_results, allowed, min_iou=cfg.VERIFIER_VEHICLE_IOU)
            if geo == "truck":
                votes["truck"] *= 1.40
            elif geo == "car":
                votes["car"] *= 1.25

            best = max(votes, key=votes.get)
            best_score = votes[best]
            default_score = votes.get(default_label, 0.0)
            if best_score > 0 and best != default_label and best_score >= max(default_score * 1.20, 0.22):
                return best
            elif best_score > 0:
                return default_label

        return default_label

    return default_label


def _parse_yolo_boxes(
    results,
    width: int,
    height: int,
    weight: float,
    names: dict | list,
    is_specialist: bool = False,
) -> tuple[list[list[float]], list[float], list[float], list[int], list[Detection]]:
    """
    Parses raw YOLO detections, applies geometric filtering (aspect ratio and area),
    and filters out invalid/padding class labels.
    """
    wbf_boxes, raw_scores, weighted_scores, labels = [], [], [], []
    dets: list[Detection] = []
    img_area = float(width * height)

    for box in results.boxes:
        raw_conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        w = max(0.0, float(x2 - x1))
        h = max(0.0, float(y2 - y1))

        # Filter out negligible area noise
        if (w * h) < cfg.MIN_BOX_AREA_FRAC * img_area:
            continue

        cls = int(box.cls[0])
        label_name = cfg.class_id_to_name(cls, names)
        if label_name is None:
            continue

        # Adaptive threshold:
        # Standard cutoff is YOLO_CONF (0.25).
        # Heavy vehicles (truck/bus) or objects with truck/bus geometry
        # are allowed down to YOLO_VEHICLE_MIN_CONF (0.08) to handle dark, low-contrast conditions.
        if raw_conf < cfg.YOLO_CONF:
            d_hint = Detection(float(x1), float(y1), float(x2), float(y2), raw_conf, label_name, cls)
            geo = _vehicle_geometry_hint(d_hint, height, width)
            min_c = getattr(cfg, "YOLO_VEHICLE_MIN_CONF", 0.08)
            aspect = w / max(1.0, h)
            if not (geo in ("truck", "bus") and aspect >= 0.70 and raw_conf >= min_c):
                continue

        # Filter out extreme aspect ratios (road markings / stripes). People and
        # motorcycles are allowed a wider range because riders are tall/thin and
        # bikes are often wide in side view.
        if h > 0:
            aspect = w / h
            min_ar = cfg.PERSON_MIN_ASPECT_RATIO if label_name == "person" else cfg.MIN_ASPECT_RATIO
            max_ar = cfg.MOTORCYCLE_MAX_ASPECT_RATIO if label_name == "motorcycle" else cfg.MAX_ASPECT_RATIO
            if aspect < min_ar or aspect > max_ar:
                continue

        wbf_boxes.append([x1 / width, y1 / height, x2 / width, y2 / height])
        raw_scores.append(raw_conf)
        weighted_scores.append(min(raw_conf * weight, 1.0))
        labels.append(cls)
        dets.append(
            Detection(
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                score=raw_conf,
                class_name=label_name,
                class_id=cls,
                supporting_models=1,
                detected_by_specialist=is_specialist,
            )
        )
    return wbf_boxes, raw_scores, weighted_scores, labels, dets


def _run_one_model(
    name: str,
    model: YOLO,
    image: np.ndarray,
    weight: float,
    width: int,
    height: int,
    is_specialist: bool = False,
):
    min_predict_conf = getattr(cfg, "YOLO_VEHICLE_MIN_CONF", 0.08)
    results = model.predict(source=image, verbose=False, conf=min_predict_conf, iou=cfg.YOLO_IOU)[0]
    names = results.names
    return name, *_parse_yolo_boxes(results, width, height, weight, names, is_specialist=is_specialist)


def _check_support(
    det: Detection,
    per_model: dict[str, list[Detection]],
    predicted_weather: str,
) -> tuple[int, bool]:
    """Calculates supporting model count and whether the designated weather specialist agreed."""
    support = 0
    specialist_supported = False
    box = det.xyxy()
    for model_name, dets in per_model.items():
        for other in dets:
            if other.class_name != det.class_name:
                continue
            if _box_iou(box, other.xyxy()) >= cfg.CONSENSUS_IOU:
                support += 1
                if model_name == predicted_weather:
                    specialist_supported = True
                break
    return max(1, support), specialist_supported


def _apply_consensus_and_threshold(
    detections: list[Detection],
    per_model: dict[str, list[Detection]],
    predicted_weather: str,
) -> list[Detection]:
    """
    Intelligent consensus gating:
    - High-confidence detections (>= HIGH_CONF_THRESHOLD) are retained.
    - Moderate detections (>= SCORE_THRESHOLD) are retained if supported by multiple
      models OR confirmed by the weather specialist.
    - Low-confidence isolated detections from mismatched models are suppressed.
    """
    kept: list[Detection] = []
    for d in detections:
        support, specialist_supported = _check_support(d, per_model, predicted_weather)
        d.supporting_models = support
        d.detected_by_specialist = specialist_supported

        if d.score >= cfg.HIGH_CONF_THRESHOLD:
            kept.append(d)
        elif d.supporting_models >= cfg.MIN_SUPPORTING_MODELS and d.score >= cfg.SCORE_THRESHOLD:
            kept.append(d)
        elif d.detected_by_specialist and d.score >= cfg.SCORE_THRESHOLD:
            kept.append(d)
        elif d.class_name in cfg.RIDER_CLASSES and d.score >= cfg.SCORE_THRESHOLD:
            # Riders and bikes are rare and often seen by only one specialist.
            kept.append(d)
    return kept


def _nms_aggregate(
    nms_boxes_xywh: list,
    nms_scores: list,
    nms_labels: list,
    names: dict | list,
    per_model: dict[str, list[Detection]],
    predicted_weather: str,
) -> list[Detection]:
    if not nms_boxes_xywh:
        return []
    # Class-wise NMS so a person overlapping a motorcycle is not suppressed.
    keep_idx: list[int] = []
    labels_arr = np.asarray(nms_labels)
    for cls in np.unique(labels_arr):
        idx = np.where(labels_arr == cls)[0]
        sub_boxes = [nms_boxes_xywh[int(i)] for i in idx]
        sub_scores = [nms_scores[int(i)] for i in idx]
        indices = cv2.dnn.NMSBoxes(
            sub_boxes,
            sub_scores,
            score_threshold=cfg.SCORE_THRESHOLD,
            nms_threshold=cfg.NMS_IOU_THRESHOLD,
        )
        if len(indices) == 0:
            continue
        for j in np.array(indices).flatten():
            keep_idx.append(int(idx[int(j)]))
    if not keep_idx:
        return []
    out: list[Detection] = []
    for i in keep_idx:
        x, y, w, h = nms_boxes_xywh[i]
        x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
        cls = int(nms_labels[i])
        label = cfg.class_id_to_name(cls, names)
        if label is None:
            continue
        score = float(nms_scores[i])
        out.append(Detection(x1, y1, x2, y2, score, label, cls))

    # Suppress nested sub-boxes (e.g. headlight inside car, torso inside person)
    out.sort(key=lambda d: d.score, reverse=True)
    clean_nms: list[Detection] = []
    for d in out:
        overlap = False
        for k in clean_nms:
            if _classes_compatible(d.class_name, k.class_name):
                continue
            if d.class_name == k.class_name:
                iou = _box_iou(d.xyxy(), k.xyxy())
                ios = _intersection_over_smaller(d.xyxy(), k.xyxy())
                if iou >= cfg.NMS_IOU_THRESHOLD or ios >= 0.65:
                    overlap = True
                    break
        if not overlap:
            clean_nms.append(d)

    return clean_nms


def _wbf_aggregate(
    all_boxes,
    all_scores,
    all_labels,
    model_weights: list[float],
    per_model: dict[str, list[Detection]],
    predicted_weather: str,
    width: int,
    height: int,
    names: dict | list,
) -> list[Detection]:
    if not all_boxes or all(len(b) == 0 for b in all_boxes):
        return []
    boxes, scores, labels = weighted_boxes_fusion(
        all_boxes,
        all_scores,
        all_labels,
        weights=model_weights,
        iou_thr=cfg.WBF_IOU_THRESHOLD,
        skip_box_thr=cfg.YOLO_CONF,
        conf_type=cfg.WBF_CONF_TYPE,
    )
    boxes = np.array(boxes)
    if len(boxes) > 0:
        boxes[:, 0] *= width
        boxes[:, 1] *= height
        boxes[:, 2] *= width
        boxes[:, 3] *= height

    wbf_kept: list[Detection] = []
    for box, score, label in zip(boxes, scores, labels):
        if score < cfg.SCORE_THRESHOLD:
            continue
        cls = int(label)
        label_name = cfg.class_id_to_name(cls, names)
        if label_name is None:
            continue
        x1, y1, x2, y2 = box.astype(float)
        wbf_kept.append(Detection(x1, y1, x2, y2, float(score), label_name, cls))

    # De-duplicate residual overlaps of the *same* class (or competing vehicles).
    # Person + motorcycle / bicycle are kept together.
    wbf_kept.sort(key=lambda d: d.score, reverse=True)
    clean: list[Detection] = []
    for d in wbf_kept:
        overlap = False
        for k in clean:
            if _classes_compatible(d.class_name, k.class_name):
                continue
            iou = _box_iou(d.xyxy(), k.xyxy())
            ios = _intersection_over_smaller(d.xyxy(), k.xyxy())
            same_class = d.class_name == k.class_name
            # Suppress if IoU is high OR if smaller box is mostly contained inside larger box
            if same_class:
                if iou >= cfg.WBF_IOU_THRESHOLD or ios >= 0.65:
                    overlap = True
                    break
        if not overlap:
            clean.append(d)

    return clean


def _iter_verifier_boxes(verifier_results: Any) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    out: list[tuple[str, float, tuple[float, float, float, float]]] = []
    if verifier_results is None:
        return out
    v_map = {
        "car": "car",
        "truck": "truck",
        "bus": "bus",
        "motorcycle": "motorcycle",
        "bicycle": "bicycle",
        "person": "person",
        "pedestrian": "person",
        "rider": "person",
    }
    for vb in verifier_results.boxes:
        conf = float(vb.conf[0])
        if conf < cfg.VERIFIER_CONF:
            continue
        v_raw = verifier_results.names[int(vb.cls[0])]
        v_cls = v_map.get(v_raw)
        if v_cls is None:
            continue
        vx1, vy1, vx2, vy2 = vb.xyxy[0].cpu().numpy()
        out.append((v_cls, conf, (float(vx1), float(vy1), float(vx2), float(vy2))))
    return out


def _has_matching(dets: list[Detection], box: tuple[float, float, float, float], class_name: str, iou_thr: float) -> bool:
    for d in dets:
        if d.class_name != class_name:
            continue
        if _box_iou(d.xyxy(), box) >= iou_thr or _intersection_over_smaller(d.xyxy(), box) >= cfg.RIDER_CONTAINMENT:
            return True
    return False


def _recover_rider_pairs(
    dets: list[Detection],
    verifier_results: Any = None,
    per_model: dict[str, list[Detection]] | None = None,
) -> list[Detection]:
    """Ensure both rider (person) and mount (motorcycle/bicycle) are shown when one is present."""
    extra: list[Detection] = []
    vboxes = _iter_verifier_boxes(verifier_results) if verifier_results is not None else []
    name_to_id = {n: i for i, n in enumerate(cfg.DAWN_CLASS_NAMES)}

    # Collect specialist candidate boxes for riders and bikes
    specialist_candidates: list[Detection] = []
    if per_model:
        for m_dets in per_model.values():
            for md in m_dets:
                if md.class_name in cfg.RIDER_CLASSES:
                    specialist_candidates.append(md)

    # 1. If motorcycle/bicycle is detected, ensure overlapping person (rider) is shown
    for d in dets:
        if d.class_name not in ("motorcycle", "bicycle"):
            continue
        if _has_matching(dets + extra, d.xyxy(), "person", cfg.RIDER_IOU):
            continue

        best = None
        best_score = 0.0

        # Check specialist detections first
        for cand in specialist_candidates:
            if cand.class_name != "person":
                continue
            score = max(_box_iou(d.xyxy(), cand.xyxy()), _intersection_over_smaller(d.xyxy(), cand.xyxy()))
            if score >= cfg.RIDER_CONTAINMENT and cand.score > best_score:
                best = cand.xyxy()
                best_score = cand.score

        # Also check verifier boxes
        for v_cls, conf, vbox in vboxes:
            if v_cls != "person":
                continue
            score = max(_box_iou(d.xyxy(), vbox), _intersection_over_smaller(d.xyxy(), vbox))
            if score >= cfg.RIDER_CONTAINMENT and conf > best_score:
                best = vbox
                best_score = conf

        if best is not None:
            extra.append(
                Detection(
                    x1=best[0], y1=best[1], x2=best[2], y2=best[3],
                    score=best_score, class_name="person", class_id=name_to_id.get("person", 1),
                )
            )

    # 2. If person is detected, ensure overlapping motorcycle/bicycle is shown
    for d in dets:
        if d.class_name != "person":
            continue
        if _has_matching(dets + extra, d.xyxy(), "motorcycle", cfg.RIDER_IOU) or _has_matching(
            dets + extra, d.xyxy(), "bicycle", cfg.RIDER_IOU
        ):
            continue

        best = None
        best_cls = None
        best_score = 0.0

        # Check specialist detections first
        for cand in specialist_candidates:
            if cand.class_name not in ("motorcycle", "bicycle"):
                continue
            score = max(_box_iou(d.xyxy(), cand.xyxy()), _intersection_over_smaller(d.xyxy(), cand.xyxy()))
            if score >= cfg.RIDER_CONTAINMENT and cand.score > best_score:
                best = cand.xyxy()
                best_cls = cand.class_name
                best_score = cand.score

        # Also check verifier boxes
        for v_cls, conf, vbox in vboxes:
            if v_cls not in ("motorcycle", "bicycle"):
                continue
            score = max(_box_iou(d.xyxy(), vbox), _intersection_over_smaller(d.xyxy(), vbox))
            if score >= cfg.RIDER_CONTAINMENT and conf > best_score:
                best = vbox
                best_cls = v_cls
                best_score = conf

        if best is not None and best_cls is not None:
            extra.append(
                Detection(
                    x1=best[0], y1=best[1], x2=best[2], y2=best[3],
                    score=best_score, class_name=best_cls, class_id=name_to_id.get(best_cls, 4),
                )
            )

    return dets + extra


def _recover_missed_vehicles(
    dets: list[Detection],
    verifier_results: Any = None,
    min_conf: float = 0.45,
) -> list[Detection]:
    """
    Recovers prominent vehicles (truck/bus/car) detected with high confidence
    by the base verifier that domain specialists completely missed due to
    low contrast or domain fine-tuning bias.
    """
    if verifier_results is None:
        return dets
    vboxes = _iter_verifier_boxes(verifier_results)
    name_to_id = {n: i for i, n in enumerate(cfg.DAWN_CLASS_NAMES)}
    recovered: list[Detection] = []

    for v_cls, conf, vbox in vboxes:
        if v_cls not in cfg.VEHICLE_CLASSES or conf < min_conf:
            continue
        matched = any(
            _box_iou(d.xyxy(), vbox) >= 0.35 or _intersection_over_smaller(d.xyxy(), vbox) >= 0.55
            for d in (dets + recovered)
        )
        if not matched:
            recovered.append(
                Detection(
                    x1=vbox[0],
                    y1=vbox[1],
                    x2=vbox[2],
                    y2=vbox[3],
                    score=conf,
                    class_name=v_cls,
                    class_id=name_to_id.get(v_cls, 8 if v_cls == "truck" else 3),
                    supporting_models=1,
                )
            )
    return dets + recovered


def _resolve_cross_class_conflicts(
    dets: list[Detection],
    verifier_results: Any = None,
    img_h: int = 1,
    img_w: int = 1,
) -> list[Detection]:
    """
    Resolves mutually exclusive cross-class collisions in adverse weather detection:
    1. Motorcycle vs Bicycle:
       A two-wheeled vehicle cannot be both a motorcycle and a bicycle simultaneously.
       Keep the higher confidence / supported detection.
    2. Motorcycle / Bicycle vs Car / Truck / Bus:
       A two-wheeler cannot be an automobile (car/truck/bus) at the same coordinates.
       When a confirmed motorcycle/bicycle overlaps a car/truck/bus (IoU >= 0.35 or IoS >= 0.50),
       suppress the false car/truck/bus duplicate box.
    3. Person (Pedestrian) vs Truck / Car / Bus:
       A pedestrian walking or standing on the road cannot be a truck or car.
       Non-specialist models sometimes hallucinate a truck box on a pedestrian's vertical silhouette.
       If a vehicle overlaps a person with IoS >= 0.50 or IoU >= 0.30, and the vehicle box is
       pedestrian-like (aspect ratio <= 1.15 or area <= 2.5 * person.area),
       suppress the false vehicle box.
    4. Vehicle Duplicates (Car vs Truck vs Bus):
       When two vehicle boxes cover the same physical vehicle (IoU >= cfg.VEHICLE_OVERLAP_IOU or IoS >= 0.65),
       keep the higher-scoring / verified vehicle box.
    """
    if not dets:
        return []

    # Step 1: Motorcycle vs Bicycle deduplication
    two_wheelers = [d for d in dets if d.class_name in ("motorcycle", "bicycle")]
    non_two_wheelers = [d for d in dets if d.class_name not in ("motorcycle", "bicycle")]
    two_wheelers.sort(key=lambda d: d.score, reverse=True)
    kept_tw: list[Detection] = []
    for d in two_wheelers:
        dup = False
        for k in kept_tw:
            if _box_iou(d.xyxy(), k.xyxy()) >= 0.35 or _intersection_over_smaller(d.xyxy(), k.xyxy()) >= 0.50:
                dup = True
                break
        if not dup:
            kept_tw.append(d)
    dets = non_two_wheelers + kept_tw

    # Step 2: Suppress car/truck/bus that overlap a confirmed motorcycle/bicycle
    kept_tw = [d for d in dets if d.class_name in ("motorcycle", "bicycle")]
    vehicles = [d for d in dets if d.class_name in cfg.VEHICLE_CLASSES]
    non_veh = [d for d in dets if d.class_name not in cfg.VEHICLE_CLASSES]
    kept_veh: list[Detection] = []
    for v in vehicles:
        is_bike_dup = False
        for b in kept_tw:
            iou = _box_iou(v.xyxy(), b.xyxy())
            ios = _intersection_over_smaller(v.xyxy(), b.xyxy())
            if iou >= 0.35 or ios >= 0.50:
                is_bike_dup = True
                break
        if not is_bike_dup:
            kept_veh.append(v)
    dets = non_veh + kept_veh

    # Step 3: Suppress false truck/car that overlaps a person
    people = [d for d in dets if d.class_name == "person"]
    clean: list[Detection] = []
    for d in dets:
        if d.class_name in cfg.VEHICLE_CLASSES:
            is_ped_dup = False
            for p in people:
                iou = _box_iou(d.xyxy(), p.xyxy())
                ios = _intersection_over_smaller(d.xyxy(), p.xyxy())
                if (iou >= 0.30 or ios >= 0.50) and (d.aspect_ratio() <= 1.15 or d.area() <= 2.5 * p.area()):
                    is_ped_dup = True
                    break
            if is_ped_dup:
                continue
        clean.append(d)

    # Step 4: Disambiguate overlapping vehicle classes (car vs truck vs bus)
    vehs = [d for d in clean if d.class_name in cfg.VEHICLE_CLASSES]
    others = [d for d in clean if d.class_name not in cfg.VEHICLE_CLASSES]
    vehs.sort(key=lambda d: d.score, reverse=True)
    final_vehs: list[Detection] = []
    for v in vehs:
        superseded = False
        for k in final_vehs:
            iou = _box_iou(v.xyxy(), k.xyxy())
            ios = _intersection_over_smaller(v.xyxy(), k.xyxy())
            if iou >= cfg.VEHICLE_OVERLAP_IOU or ios >= 0.65:
                geo_k = _vehicle_geometry_hint(k, img_h, img_w)
                geo_v = _vehicle_geometry_hint(v, img_h, img_w)

                if v.class_name in ("truck", "bus") and k.class_name == "car":
                    if geo_v in ("truck", "bus") or geo_k in ("truck", "bus"):
                        final_vehs.remove(k)
                        final_vehs.append(v)
                        superseded = True
                        break

                if k.class_name in ("truck", "bus") and v.class_name == "car":
                    if geo_k in ("truck", "bus") or geo_v in ("truck", "bus"):
                        superseded = True
                        break

                if v.class_name == k.class_name or v.score <= k.score:
                    superseded = True
                    break
                else:
                    final_vehs.remove(k)
                    break

        if not superseded:
            final_vehs.append(v)

    return others + final_vehs


def _resolve_vehicle_duplicates(
    dets: list[Detection],
    verifier_results: Any = None,
    img_h: int = 1,
    img_w: int = 1,
) -> list[Detection]:
    """Backward-compatible alias for _resolve_cross_class_conflicts."""
    return _resolve_cross_class_conflicts(dets, verifier_results, img_h, img_w)


def run_detection_pipeline(
    image_bgr: np.ndarray,
    yolo_models: dict[str, YOLO],
    weather_model,
    device: torch.device,
    verifier: YOLO | None = None,
    refine_classes: bool = True,
) -> ModelOutput:
    t0 = time.perf_counter()
    height, width = image_bgr.shape[:2]
    weather_label, weather_probs = predict_weather(image_bgr, weather_model, device)
    weights_map = compute_weather_weights(weather_probs, weather_label)

    all_wbf_boxes, all_wbf_scores, all_wbf_labels = [], [], []
    nms_boxes_xywh, nms_scores, nms_labels = [], [], []
    per_model: dict[str, list[Detection]] = {}
    reference_names = cfg.DAWN_CLASS_NAMES

    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(
                _run_one_model,
                name,
                model,
                image_bgr,
                weights_map.get(name, 1.0),
                width,
                height,
                name == weather_label,
            )
            for name, model in yolo_models.items()
        ]
        for f in futures:
            name, wbf_b, raw_s, w_s, labels, dets = f.result()
            per_model[name] = dets
            all_wbf_boxes.append(wbf_b)
            all_wbf_scores.append(raw_s)
            all_wbf_labels.append(labels)
            for b, sc, lb in zip(wbf_b, w_s, labels):
                x1, y1, x2, y2 = b[0] * width, b[1] * height, b[2] * width, b[3] * height
                nms_boxes_xywh.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
                nms_scores.append(sc)
                nms_labels.append(lb)

    # Generalist Agent contributes foundational COCO semantics to the ensemble
    verifier_preds = None
    if verifier is not None:
        try:
            verifier_preds = verifier.predict(source=image_bgr, conf=cfg.YOLO_CONF, verbose=False)[0]
        except Exception:
            verifier_preds = None

        if verifier_preds is not None:
            coco_map = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
            g_wbf_b, g_raw_s, g_lbs, g_dets = [], [], [], []
            g_weight = getattr(cfg, "GENERALIST_WEIGHT", 1.60)
            for box in verifier_preds.boxes:
                cid = int(box.cls[0].item())
                sc = float(box.conf[0].item())
                if cid in coco_map:
                    cname = coco_map[cid]
                    dawn_cid = [k for k, v in cfg.DAWN_LABEL_ID_TO_NAME.items() if v == cname][0]
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    g_wbf_b.append([x1 / width, y1 / height, x2 / width, y2 / height])
                    g_raw_s.append(sc)
                    g_lbs.append(dawn_cid)
                    g_dets.append(Detection(float(x1), float(y1), float(x2), float(y2), sc, cname, dawn_cid))
                    nms_boxes_xywh.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
                    nms_scores.append(sc)
                    nms_labels.append(dawn_cid)
            if len(g_wbf_b) > 0:
                per_model["generalist"] = g_dets
                all_wbf_boxes.append(g_wbf_b)
                all_wbf_scores.append(g_raw_s)
                all_wbf_labels.append(g_lbs)

    infer_ms = (time.perf_counter() - t0) * 1000.0

    t_nms = time.perf_counter()
    nms_dets = _nms_aggregate(
        nms_boxes_xywh, nms_scores, nms_labels, reference_names, per_model, weather_label
    )
    nms_ms = (time.perf_counter() - t_nms) * 1000.0

    t_wbf = time.perf_counter()
    wbf_weights = [weights_map[name] for name in yolo_models]
    if verifier is not None and "generalist" in per_model:
        wbf_weights.append(g_weight)
    wbf_dets = _wbf_aggregate(
        all_wbf_boxes,
        all_wbf_scores,
        all_wbf_labels,
        wbf_weights,
        per_model,
        weather_label,
        width,
        height,
        reference_names,
    )
    wbf_ms = (time.perf_counter() - t_wbf) * 1000.0

    # Class refinement, rider pair recovery, and vehicle duplicate resolution
    if refine_classes and verifier_preds is None and verifier is not None:
        try:
            verifier_preds = verifier.predict(source=image_bgr, conf=cfg.VERIFIER_CONF, verbose=False)[0]
        except Exception:
            verifier_preds = None

    if refine_classes and verifier_preds is not None:
        for d in nms_dets:
            d.class_name = refine_label(d.xyxy(), d.class_name, verifier_preds, height, width, d)
        for d in wbf_dets:
            d.class_name = refine_label(d.xyxy(), d.class_name, verifier_preds, height, width, d)
        for m_dets in per_model.values():
            for d in m_dets:
                d.class_name = refine_label(d.xyxy(), d.class_name, verifier_preds, height, width, d)

        # Disambiguate overlapping vehicle classes and cross-class collisions cleanly
        nms_dets = _resolve_cross_class_conflicts(nms_dets, verifier_preds, height, width)
        wbf_dets = _resolve_cross_class_conflicts(wbf_dets, verifier_preds, height, width)

        for mname in per_model:
            per_model[mname] = _resolve_cross_class_conflicts(per_model[mname], verifier_preds, height, width)

    return ModelOutput(
        weather=weather_label,
        weather_probs=weather_probs,
        model_weights=weights_map,
        per_model=per_model,
        nms=nms_dets,
        wbf=wbf_dets,
        inference_ms=infer_ms,
        aggregation_nms_ms=nms_ms,
        aggregation_wbf_ms=wbf_ms,
    )


def detections_to_arrays(detections: list[Detection]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not detections:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), []
    boxes = np.array([d.xyxy() for d in detections], dtype=np.float32)
    scores = np.array([d.score for d in detections], dtype=np.float32)
    names = [d.class_name for d in detections]
    return boxes, scores, names
