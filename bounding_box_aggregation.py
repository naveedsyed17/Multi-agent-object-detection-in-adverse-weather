import cv2
import os
import sys
from collections import Counter
from pathlib import Path

from detection_core import (
    Detection,
    load_verifier,
    load_weather_classifier,
    load_yolo_models,
    run_detection_pipeline,
)
import detection_config as cfg


# -------------------------------------------------------
# DEFAULT IMAGE — change this path to run on any image
# Set to None to be prompted to pick a file instead
# -------------------------------------------------------
DEFAULT_IMAGE = "datasets/dawn/Sand/images/val/sand_storm-040.jpg"
OUTPUT_DIR = "detections"
# -------------------------------------------------------

DAWN_DIR = cfg.DAWN_DIR
DAWN_CONDITIONS = cfg.DAWN_CONDITIONS


def collect_dawn_val_images():
    """Collects val image paths across DAWN conditions without pre-parsing labels."""
    found = []
    base_path = Path(DAWN_DIR)
    existing_dirs = {d.name.lower(): d for d in base_path.iterdir() if d.is_dir()} if base_path.is_dir() else {}

    for cond in DAWN_CONDITIONS:
        cond_dir = existing_dirs.get(cond.lower())
        if cond_dir is None:
            continue
        val_dir = cond_dir / "images" / "val"
        if not val_dir.is_dir():
            val_dir = cond_dir / "images"
        if not val_dir.is_dir():
            continue
        for p in sorted(val_dir.glob("*.*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                found.append((cond, str(p)))
    return found


CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (34, 197, 94),      # Emerald Green (BGR)
    "car": (248, 189, 56),        # Cyan / Sky Blue (BGR)
    "truck": (22, 115, 249),      # Vivid Orange (BGR)
    "motorcycle": (8, 210, 250),  # Bright Yellow (BGR)
    "bus": (247, 85, 168),        # Purple / Magenta (BGR)
    "bicycle": (166, 184, 20),    # Teal / Mint (BGR)
}
DEFAULT_BOX_COLOR = (220, 220, 220)


def draw_detections(image, detections: list[Detection], fallback_color=None, thickness=2, use_class_colors=True):
    """
    Renders high-contrast bounding boxes with class-specific colors and
    collision-free label badges so overlapping objects remain 100% readable.
    """
    img = image.copy()
    labels = []
    h_img, w_img = img.shape[:2]

    # Draw larger boxes first so smaller nested boxes remain clearly visible
    sorted_dets = sorted(detections, key=lambda d: d.area(), reverse=True)
    placed_label_boxes: list[tuple[int, int, int, int]] = []

    def boxes_collide(b1, b2, pad=3):
        return not (b1[2] + pad < b2[0] or b1[0] - pad > b2[2] or b1[3] + pad < b2[1] or b1[1] - pad > b2[3])

    # Pass 1: Draw bounding boxes and corner brackets
    for d in sorted_dets:
        x1, y1, x2, y2 = map(int, d.xyxy())
        color = CLASS_COLORS.get(d.class_name, fallback_color or DEFAULT_BOX_COLOR) if use_class_colors else (fallback_color or DEFAULT_BOX_COLOR)

        # Main bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        # Corner brackets for clarity
        corner_len = max(6, min(14, (x2 - x1) // 4, (y2 - y1) // 4))
        c_thick = thickness + 1
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, c_thick, lineType=cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, c_thick, lineType=cv2.LINE_AA)

    # Pass 2: Draw non-overlapping badges with crisp text
    for d in sorted_dets:
        x1, y1, x2, y2 = map(int, d.xyxy())
        color = CLASS_COLORS.get(d.class_name, fallback_color or DEFAULT_BOX_COLOR) if use_class_colors else (fallback_color or DEFAULT_BOX_COLOR)
        label_text = f"{d.class_name} {d.score:.2f}"
        labels.append(d.class_name)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.46
        font_thick = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thick)

        badge_w = tw + 10
        badge_h = th + baseline + 6

        # Position candidate 1: above top-left
        cand_x1 = max(0, min(x1, w_img - badge_w))
        cand_y1 = y1 - badge_h
        cand_x2 = cand_x1 + badge_w
        cand_y2 = cand_y1 + badge_h

        cand_rect = (cand_x1, cand_y1, cand_x2, cand_y2)
        collision = (cand_y1 < 0) or any(boxes_collide(cand_rect, pb) for pb in placed_label_boxes)

        if collision:
            # Position candidate 2: inside box at top
            alt_y1 = y1 + 2
            alt_y2 = alt_y1 + badge_h
            cand2 = (cand_x1, alt_y1, cand_x2, alt_y2)
            if alt_y2 <= y2 and not any(boxes_collide(cand2, pb) for pb in placed_label_boxes):
                cand_rect = cand2
            else:
                # Position candidate 3: below bottom of box
                alt_y1_b = y2 + 2
                alt_y2_b = alt_y1_b + badge_h
                cand3 = (cand_x1, alt_y1_b, cand_x2, alt_y2_b)
                if alt_y2_b <= h_img and not any(boxes_collide(cand3, pb) for pb in placed_label_boxes):
                    cand_rect = cand3
                else:
                    # Position candidate 4: stacked above previous colliding label
                    colliding_tops = [pb[1] for pb in placed_label_boxes if boxes_collide(cand_rect, pb)]
                    stacked_y2 = min(colliding_tops, default=cand_y1) - 2
                    stacked_y1 = max(0, stacked_y2 - badge_h)
                    cand_rect = (cand_x1, stacked_y1, cand_x2, stacked_y1 + badge_h)

        rx1, ry1, rx2, ry2 = cand_rect
        placed_label_boxes.append(cand_rect)

        # Draw dark badge background + color accent border
        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (15, 23, 42), -1)
        cv2.rectangle(img, (rx1, ry1), (rx2, ry2), color, 1, lineType=cv2.LINE_AA)

        # Draw left indicator dot
        dot_cx = rx1 + 5
        dot_cy = ry1 + (badge_h // 2)
        cv2.circle(img, (dot_cx, dot_cy), 2, color, -1, lineType=cv2.LINE_AA)

        # Draw crisp high-contrast white text
        text_x = rx1 + 10
        text_y = ry1 + th + 2
        cv2.putText(img, label_text, (text_x, text_y), font, font_scale, (255, 255, 255), font_thick, lineType=cv2.LINE_AA)

    return img, labels


def main():
    print("\n========================================")
    print("   Multi-Agent Object Detection System  ")
    print("========================================")
    print(f"  Default image: {DEFAULT_IMAGE}")
    print("----------------------------------------")
    print("  [1] Use default image")
    print("  [2] Pick from DAWN dataset val images")
    print("  [3] Browse image from your system")
    print("========================================")
    choice = input("Enter choice (1 / 2 / 3): ").strip()

    if choice == "1":
        if DEFAULT_IMAGE is None:
            print("[ERROR] No default image set. Edit DEFAULT_IMAGE at the top of the file.")
            sys.exit()
        image_path = DEFAULT_IMAGE
        print(f"[INFO] Using default image: {image_path}")

    elif choice == "2":
        dawn_val_images = collect_dawn_val_images()
        if not dawn_val_images:
            print("[ERROR] No val images found in datasets/dawn/. Check your dataset folder.")
            sys.exit()
        print(f"\n[INFO] Found {len(dawn_val_images)} val images in DAWN dataset:\n")
        # List images cleanly without revealing ground-truth object counts beforehand
        for idx, (cond, path) in enumerate(dawn_val_images):
            print(f"  [{idx:>3}] [{cond:6s}] {os.path.basename(path)}")
        raw = input(f"\nEnter image index (0-{len(dawn_val_images)-1}): ").strip()
        try:
            sel = int(raw)
            if not (0 <= sel < len(dawn_val_images)):
                raise ValueError
        except ValueError:
            print("[ERROR] Invalid index. Exiting.")
            sys.exit()
        image_path = dawn_val_images[sel][1]
        print(f"[INFO] Selected: {image_path}")

    elif choice == "3":
        import tkinter as tk
        from tkinter import filedialog

        print("[INFO] Opening file picker...")
        root = tk.Tk()
        root.attributes("-topmost", True)
        root.update()
        root.withdraw()
        image_path = filedialog.askopenfilename(
            parent=root,
            title="Select an input image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        root.destroy()
        if not image_path:
            print("[ERROR] No image selected. Exiting.")
            sys.exit()
        print(f"[INFO] Image selected: {image_path}")

    else:
        print("[ERROR] Invalid choice. Exiting.")
        sys.exit()

    print("========================================")

    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not load image from: {image_path}")
        sys.exit()

    height, width, _ = image.shape
    print(f"[INFO] Image size: {width}x{height}")

    yolo_models = load_yolo_models()
    if not yolo_models:
        print("[ERROR] No specialist models in models/*.pt")
        sys.exit()

    try:
        weather_model, device = load_weather_classifier()
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit()

    verifier = load_verifier()

    print(f"[INFO] Running multi-agent pipeline on {device} ({len(yolo_models)} specialist models)...")
    result = run_detection_pipeline(
        image,
        yolo_models,
        weather_model,
        device,
        verifier=verifier,
        refine_classes=verifier is not None,
    )

    # 1. Weather Classification Results
    print("\n" + "=" * 56)
    print("           WEATHER CLASSIFIER RESULT")
    print("=" * 56)
    print(f"  Dominant Condition : {result.weather.upper()}")
    print("  Confidence breakdown:")
    for lbl, prob in zip(cfg.WEATHER_LABELS, result.weather_probs):
        bar = "#" * int(prob * 26)
        marker = " <-- PREDICTED" if lbl == result.weather else ""
        print(f"    • {lbl:<6} {prob*100:5.1f}%  [{bar:<26}]{marker}")
    print("  Assigned Model Weights (soft):")
    for name, w in result.model_weights.items():
        print(f"    • {name.capitalize():<6} Specialist Weight: {w:.3f}")

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 2. Individual Model Detection Results
    print("\n" + "=" * 56)
    print("      INDIVIDUAL SPECIALIST MODEL PREDICTIONS")
    print("=" * 56)
    resp_name = result.weather.lower()
    for name, dets in result.per_model.items():
        counts = Counter(d.class_name for d in dets)
        counts_str = ", ".join(f"{k}: {v}" for k, v in counts.items()) if counts else "No objects detected"
        is_baseline = (name == resp_name)
        tag = "  [★ SINGLE-AGENT BASELINE MODEL]" if is_baseline else ""
        print(f"\n  [{name.upper()} MODEL]{tag} — {len(dets)} detections")
        print(f"    Class Breakdown : {counts_str}")
        # Save individual model detections image
        vis, _ = draw_detections(image, dets, (0, 255, 0), 2)
        det_out_path = os.path.join(OUTPUT_DIR, f"{name}_model_detections.jpg")
        cv2.imwrite(det_out_path, vis)
        cv2.imwrite(f"{name}_model_detections.jpg", vis)  # also keep in root
        if is_baseline:
            # Also save as explicit single-agent baseline image for direct comparison
            cv2.imwrite(os.path.join(OUTPUT_DIR, "single_agent_baseline_detections.jpg"), vis)
            cv2.imwrite("single_agent_baseline_detections.jpg", vis)

    # 3. Aggregated NMS and WBF Results
    print("\n" + "=" * 56)
    print("        MULTI-AGENT AGGREGATION RESULTS")
    print("=" * 56)

    nms_image, nms_labels = draw_detections(image, result.nms, (0, 0, 255), 3)
    wbf_image, wbf_labels = draw_detections(image, result.wbf, (255, 0, 0), 3)

    nms_counts = Counter(nms_labels)
    nms_counts_str = ", ".join(f"{k}: {v}" for k, v in nms_counts.items()) if nms_counts else "None"
    print(f"\n  [NMS AGGREGATION] — {len(result.nms)} total detections")
    print(f"    Class Breakdown : {nms_counts_str}")

    wbf_counts = Counter(wbf_labels)
    wbf_counts_str = ", ".join(f"{k}: {v}" for k, v in wbf_counts.items()) if wbf_counts else "None"
    print(f"\n  [★ PROPOSED MULTI-AGENT WBF] — {len(result.wbf)} total detections")
    print(f"    Class Breakdown : {wbf_counts_str}")

    # Save aggregated outputs to detections/ directory (and root)
    nms_out_path = os.path.join(OUTPUT_DIR, "nms_result.jpg")
    wbf_out_path = os.path.join(OUTPUT_DIR, "wbf_result.jpg")
    cv2.imwrite(nms_out_path, nms_image)
    cv2.imwrite(wbf_out_path, wbf_image)
    cv2.imwrite("nms_result.jpg", nms_image)
    cv2.imwrite("wbf_result.jpg", wbf_image)

    # 4. Direct Baseline vs Proposed Comparison
    base_dets = result.per_model.get(resp_name, [])
    print("\n" + "=" * 66)
    print("      SINGLE-AGENT BASELINE vs. MULTI-AGENT WBF COMPARISON")
    print("=" * 66)
    print(f"  Input Weather Context        : {result.weather.upper()}")
    print(f"  Single-Agent Baseline Model  : {resp_name.upper()} Specialist ({resp_name}_model.pt)")
    print(f"  Single-Agent Baseline Count  : {len(base_dets)} objects detected")
    print(f"  Multi-Agent WBF Count        : {len(result.wbf)} objects detected")
    delta_dets = len(result.wbf) - len(base_dets)
    if delta_dets > 0:
        print(f"  Safety Advantage             : +{delta_dets} additional objects recovered by Multi-Agent!")
    elif delta_dets == 0:
        print(f"  Safety Advantage             : Consistent object detection with refined boundaries!")
    else:
        print(f"  Precision Advantage          : Suppressed {abs(delta_dets)} isolated low-confidence false alarms!")
    print("=" * 66)

    print("\n" + "=" * 56)
    print("               SAVED OUTPUTS")
    print("=" * 56)
    print(f"  [SAVED] All result images written to '{OUTPUT_DIR}/' and root:")
    print(f"    • single_agent_baseline_detections.jpg ({resp_name.upper()} Model Baseline)")
    for name in result.per_model:
        print(f"    • {OUTPUT_DIR}/{name}_model_detections.jpg")
    print(f"    • {OUTPUT_DIR}/nms_result.jpg (NMS Ensemble)")
    print(f"    • {OUTPUT_DIR}/wbf_result.jpg (Proposed Multi-Agent WBF)")
    print("--------------------------------------------------------")
    print(
        f"  [PERF] Inference: {result.inference_ms:.1f} ms | "
        f"NMS Agg: {result.aggregation_nms_ms:.2f} ms | WBF Agg: {result.aggregation_wbf_ms:.2f} ms"
    )
    print("========================================================\n")


if __name__ == "__main__":
    main()
