"""
Shared configuration for the multi-agent detection pipeline and evaluation.
Class indices match datasets/dawn/*/*.yaml (nc=9).
"""

from __future__ import annotations

# Official DAWN / YOLO training class list (index = class id in labels and model output)
DAWN_CLASS_NAMES: list[str] = [
    "empty0",     # 0 — padding slot in DAWN exports; never a real object
    "person",     # 1
    "bicycle",    # 2
    "car",        # 3
    "motorcycle", # 4
    "empty5",     # 5
    "bus",        # 6
    "empty7",     # 7
    "truck",      # 8
]

# Classes used for metrics and reporting (non-empty only)
EVAL_CLASS_NAMES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
]

WEATHER_LABELS: list[str] = ["fog", "rain", "snow", "sand"]

YOLO_MODEL_PATHS: dict[str, str] = {
    "fog": "models/fog_model.pt",
    "rain": "models/rain_streaks.pt",
    "snow": "models/snow_model.pt",
    "sand": "models/sand_model.pt",
}

WEATHER_MODEL_PATH = "models/weather_classifier_trained.pt"
WEATHER_MODEL_FALLBACK = "models/weather_classification_model.2780701652526447"

VERIFIER_CANDIDATES = ("yolov8s.pt", "models/clear_model.pt")

DAWN_DIR = "datasets/dawn"
DAWN_CONDITIONS = ["fog", "rain", "snow", "sand"]

# Raw detection threshold for individual YOLO specialist models
YOLO_CONF = 0.22
YOLO_VEHICLE_MIN_CONF = 0.20  # Calibrated to suppress background pavement/glare noise while retaining true heavy vehicles
YOLO_IOU = 0.45

# Aggregation settings (tuned for multi-model adverse weather ensemble)
SCORE_THRESHOLD = 0.25
NMS_IOU_THRESHOLD = 0.48
WBF_IOU_THRESHOLD = 0.52
WBF_CONF_TYPE = "max"  # Retains specialist model confidence without penalizing missing detections from other conditions

# Specialist boost uses softmax weather probs (see detection_core.compute_weather_weights)
# Boost the detected condition specialist without crushing valid detections from other models
SPECIALIST_BOOST = 1.60
NON_SPECIALIST_WEIGHT = 0.20
GENERALIST_WEIGHT = 1.60

# Consensus gating:
# Distinguish high-confidence detections from weak single-model background noise (e.g. road markings / reflections)
HIGH_CONF_THRESHOLD = 0.50
MIN_SUPPORTING_MODELS = 2
CONSENSUS_IOU = 0.45

# Geometric filters to prevent road markings, shadows, and reflections from becoming false positives:
# Road markings / stripes have extreme aspect ratios (w/h > 5.5 or < 0.15)
MIN_ASPECT_RATIO = 0.15
MAX_ASPECT_RATIO = 5.50
PERSON_MIN_ASPECT_RATIO = 0.08  # standing / riding people are tall and thin
MOTORCYCLE_MAX_ASPECT_RATIO = 6.50
MIN_BOX_AREA_FRAC = 0.0004  # Minimum box area as fraction of image

# Nested objects that must be allowed to overlap (rider on a motorcycle/bicycle)
COMPATIBLE_OVERLAP_PAIRS = (
    frozenset({"person", "motorcycle"}),
    frozenset({"person", "bicycle"}),
)
VEHICLE_CLASSES = ("car", "truck", "bus")
RIDER_CLASSES = ("person", "motorcycle", "bicycle")

# Verifier (COCO YOLO) refines vehicle subclasses on high-overlap boxes
VERIFIER_CONF = 0.45
VERIFIER_MIN_IOU = 0.40
VERIFIER_VEHICLE_IOU = 0.45
RIDER_IOU = 0.15
RIDER_CONTAINMENT = 0.35
VEHICLE_OVERLAP_IOU = 0.55

# DAWN label file class id → canonical name (same indices as training yaml)
DAWN_LABEL_ID_TO_NAME: dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
}


def class_id_to_name(cls_id: int, names: dict[int, str] | list[str] | None = None) -> str | None:
    """Map model class index to display name; None if padding / invalid."""
    if names is None:
        names = DAWN_CLASS_NAMES
    if isinstance(names, dict):
        raw = names.get(int(cls_id), "")
    elif 0 <= int(cls_id) < len(names):
        raw = names[int(cls_id)]
    else:
        return None
    if not raw or str(raw).startswith("empty"):
        return None
    return str(raw)


def is_eval_class(name: str | None) -> bool:
    return name in EVAL_CLASS_NAMES
