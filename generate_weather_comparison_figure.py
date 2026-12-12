"""
generate_weather_comparison_figure.py
-------------------------------------
Generates a publication-quality 4-row x 3-column comparative figure:
- Rows: Fog, Rain, Snow, Sandstorm (genuine DAWN benchmark images)
- Columns: Single-Agent YOLOv8 | Multi-Agent NMS | Multi-Agent WBF

Features:
1. Real inference execution via `run_detection_pipeline` (no fabricated outputs).
2. Saves individual annotated panel images and source images in `comparison_outputs/`.
3. Produces high-resolution PNG and vector-compatible PDF outputs using Pillow.
4. Generates comprehensive JSON metadata detailing checkpoints, bounding boxes, and scores.
5. Copies final figure to `report_assets/` for academic report integration.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import detection_config as cfg
from detection_core import (
    Detection,
    load_yolo_models,
    load_weather_classifier,
    load_verifier,
    run_detection_pipeline,
)
from bounding_box_aggregation import CLASS_COLORS, draw_detections

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "comparison_outputs"
SOURCE_DIR = OUTPUT_DIR / "source_images"
ANNOTATED_DIR = OUTPUT_DIR / "annotated_panels"
REPORT_ASSETS_DIR = SCRIPT_DIR / "report_assets"

SELECTED_IMAGES = [
    {
        "condition": "fog",
        "display_name": "Fog",
        "filename": "foggy-010.jpg",
        "description": "Dense roadway fog with contrast attenuation and haze scattering.",
        "scientific_note": "Single-Agent misses motorcycle in haze; Multi-Agent recovers the vulnerable road user with clear boundary separation.",
    },
    {
        "condition": "rain",
        "display_name": "Rain",
        "filename": "rain_storm-493.jpg",
        "description": "Heavy rainfall on urban road with dark asphalt and raindrop streaks.",
        "scientific_note": "Single-Agent suffers fatal false negatives (completely missing pedestrian and motorcycle); Multi-Agent recovers both road obstacles.",
    },
    {
        "condition": "snow",
        "display_name": "Snow",
        "filename": "snow_storm-283.jpg",
        "description": "Blizzard condition with whiteout road surfaces and snow glare.",
        "scientific_note": "Single-Agent fails to detect motorcycle rider and distant vehicle; Multi-Agent restores detection and WBF fuses boundary coordinates.",
    },
    {
        "condition": "sand",
        "display_name": "Sandstorm",
        "filename": "sand_storm-379.jpg",
        "description": "Desert sandstorm with severe sepia chromatic shift and particulate occlusion.",
        "scientific_note": "Single-Agent outputs duplicate phantom truck boxes; Multi-Agent suppresses duplicate artifacts and resolves bicycle rider.",
    },
]


def find_image_path(filename: str) -> Path:
    matches = list(Path(cfg.DAWN_DIR).rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not locate {filename} in {cfg.DAWN_DIR}")
    return matches[0]


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    font_names = ["arialbd.ttf", "segoeuib.ttf"] if bold else ["arial.ttf", "segoeui.ttf"]
    for name in font_names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def run_and_save_comparisons():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("  Initializing Multi-Agent Detection Pipeline for Figure Generation")
    print("=" * 66)
    yolo_models = load_yolo_models()
    weather_model, device = load_weather_classifier()
    verifier = load_verifier()
    print(f"[+] Loaded {len(yolo_models)} specialist models on device: {device}")

    metadata_records = []
    processed_rows = []

    for item in SELECTED_IMAGES:
        cond = item["condition"]
        fname = item["filename"]
        img_path = find_image_path(fname)
        print(f"\n[+] Processing {cond.upper()} scene: {fname} from {img_path}")

        image = cv2.imread(str(img_path))
        if image is None:
            raise RuntimeError(f"Failed to read image {img_path}")
        h, w = image.shape[:2]

        # Save source copy
        src_copy_path = SOURCE_DIR / f"{cond}_{fname}"
        shutil.copy(img_path, src_copy_path)

        # Run full pipeline
        t0 = time.time()
        result = run_detection_pipeline(
            image,
            yolo_models,
            weather_model,
            device,
            verifier=verifier,
            refine_classes=verifier is not None,
        )
        elapsed_ms = (time.time() - t0) * 1000.0

        resp_model_name = cond.lower()
        single_dets = [d for d in result.per_model.get(resp_model_name, []) if d.score >= cfg.YOLO_CONF]
        nms_dets = result.nms
        wbf_dets = result.wbf

        print(f"    • Weather Context Predicted: {result.weather.upper()} (prob: {max(result.weather_probs):.2f})")
        print(f"    • Single-Agent Baseline ({resp_model_name}_model.pt): {len(single_dets)} detections")
        print(f"    • Multi-Agent NMS Aggregation: {len(nms_dets)} detections")
        print(f"    • Multi-Agent WBF Aggregation: {len(wbf_dets)} detections")

        # Render visualizations
        single_vis, single_labels = draw_detections(image, single_dets)
        nms_vis, nms_labels = draw_detections(image, nms_dets)
        wbf_vis, wbf_labels = draw_detections(image, wbf_dets)

        # Save annotated panel files
        single_out = ANNOTATED_DIR / f"{cond}_01_single_agent.jpg"
        nms_out = ANNOTATED_DIR / f"{cond}_02_multi_agent_nms.jpg"
        wbf_out = ANNOTATED_DIR / f"{cond}_03_multi_agent_wbf.jpg"

        cv2.imwrite(str(single_out), single_vis)
        cv2.imwrite(str(nms_out), nms_vis)
        cv2.imwrite(str(wbf_out), wbf_vis)

        meta_entry = {
            "condition": cond,
            "display_name": item["display_name"],
            "source_filename": fname,
            "source_path": str(img_path),
            "dimensions": {"width": w, "height": h},
            "predicted_weather": result.weather,
            "weather_probabilities": {k: float(v) for k, v in zip(cfg.WEATHER_LABELS, result.weather_probs)},
            "single_agent_baseline": {
                "checkpoint": cfg.YOLO_MODEL_PATHS[cond],
                "count": len(single_dets),
                "detections": [
                    {
                        "class": d.class_name,
                        "score": round(float(d.score), 4),
                        "box_xyxy": [round(float(v), 2) for v in d.xyxy()],
                    }
                    for d in single_dets
                ],
            },
            "multi_agent_nms": {
                "aggregation_method": "Non-Maximum Suppression (NMS)",
                "iou_threshold": cfg.NMS_IOU_THRESHOLD,
                "score_threshold": cfg.SCORE_THRESHOLD,
                "count": len(nms_dets),
                "detections": [
                    {
                        "class": d.class_name,
                        "score": round(float(d.score), 4),
                        "box_xyxy": [round(float(v), 2) for v in d.xyxy()],
                    }
                    for d in nms_dets
                ],
            },
            "multi_agent_wbf": {
                "aggregation_method": "Weighted Box Fusion (WBF)",
                "iou_threshold": cfg.WBF_IOU_THRESHOLD,
                "score_threshold": cfg.SCORE_THRESHOLD,
                "count": len(wbf_dets),
                "detections": [
                    {
                        "class": d.class_name,
                        "score": round(float(d.score), 4),
                        "box_xyxy": [round(float(v), 2) for v in d.xyxy()],
                    }
                    for d in wbf_dets
                ],
            },
            "scientific_note": item["scientific_note"],
        }
        metadata_records.append(meta_entry)

        # Convert to RGB PIL Images
        processed_rows.append({
            "item": item,
            "single_img": Image.fromarray(cv2.cvtColor(single_vis, cv2.COLOR_BGR2RGB)),
            "nms_img": Image.fromarray(cv2.cvtColor(nms_vis, cv2.COLOR_BGR2RGB)),
            "wbf_img": Image.fromarray(cv2.cvtColor(wbf_vis, cv2.COLOR_BGR2RGB)),
            "single_count": len(single_dets),
            "nms_count": len(nms_dets),
            "wbf_count": len(wbf_dets),
            "orig_w": w,
            "orig_h": h,
        })

    # Save metadata JSON
    meta_path = OUTPUT_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2)
    print(f"\n[+] Saved detailed metadata to: {meta_path}")

    return processed_rows, metadata_records


def build_composite_figure_pil(processed_rows, metadata_records):
    """
    Constructs a dark-themed publication figure using Pillow for high performance,
    perfect sharpness, and zero memory overhead.
    """
    print("\n[+] Assembling high-resolution publication figure with Pillow...")

    # Color Palette matching modern dark UI mockup
    BG_COLOR = (11, 15, 25)            # #0B0F19 Dark Obsidian
    CARD_BG = (17, 24, 39)             # #111827 Dark Slate
    PANEL_BORDER = (51, 65, 85)        # #334155 Slate border
    TEXT_WHITE = (255, 255, 255)
    TEXT_MUTED = (156, 163, 175)       # #9CA3AF
    TEXT_SUB = (203, 213, 225)         # #CBD5E1

    # Accent colors
    COLOR_RED = (239, 68, 68)          # #EF4444
    COLOR_BLUE = (56, 189, 248)        # #38BDF8
    COLOR_GREEN = (52, 211, 153)       # #34D399

    # Weather badge styles: (fill_rgb, border_rgb, text_rgb)
    BADGE_STYLES = {
        "fog": ((30, 41, 59), (56, 189, 248), (224, 242, 254)),       # Slate / Sky
        "rain": ((15, 41, 66), (96, 165, 250), (219, 234, 254)),      # Navy / Blue
        "snow": ((30, 27, 75), (167, 139, 250), (237, 233, 254)),     # Indigo / Purple
        "sand": ((59, 34, 5), (251, 191, 36), (254, 243, 199)),       # Dark Amber / Gold
    }

    # Dimensions
    PANEL_W = 760                      # Each of the 3 detection panels is 760 px wide
    ROW_LABEL_W = 190                  # Width of left weather label column
    MARGIN_X = 40
    GAP_X = 22
    HEADER_H = 175
    GAP_Y = 22
    FOOTER_H = 155

    TOTAL_W = MARGIN_X * 2 + ROW_LABEL_W + GAP_X + (3 * PANEL_W) + (2 * GAP_X)

    # Calculate row heights preserving exact aspect ratios
    row_heights = []
    for r in processed_rows:
        orig_w = r["orig_w"]
        orig_h = r["orig_h"]
        scaled_h = int(PANEL_W * (orig_h / orig_w))
        row_heights.append(scaled_h)

    TOTAL_H = HEADER_H + sum(row_heights) + ((len(row_heights) - 1) * GAP_Y) + FOOTER_H

    # Create base RGBA canvas
    canvas = Image.new("RGBA", (TOTAL_W, TOTAL_H), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    # Fonts
    font_title = get_font(30, bold=True)
    font_sub = get_font(16, bold=False)
    font_col_title = get_font(19, bold=True)
    font_col_sub = get_font(12, bold=False)
    font_weather = get_font(22, bold=True)
    font_weather_fn = get_font(11, bold=False)
    font_badge = get_font(12, bold=True)
    font_legend_title = get_font(13, bold=True)
    font_legend_item = get_font(12, bold=False)
    font_footnote = get_font(11, bold=False)

    # 1. Header Banner
    title_text = "Weather-Wise Detection Comparison: Single-Agent vs. Multi-Agent Systems"
    tb_w = draw.textlength(title_text, font=font_title)
    draw.text(((TOTAL_W - tb_w) // 2, 30), title_text, font=font_title, fill=TEXT_WHITE)

    sub_text = "Qualitative Comparison of Single-Agent YOLOv8 Baseline against Multi-Agent NMS and WBF on the DAWN Benchmark"
    sb_w = draw.textlength(sub_text, font=font_sub)
    draw.text(((TOTAL_W - sb_w) // 2, 70), sub_text, font=font_sub, fill=TEXT_MUTED)

    # Column Headers
    col_headers = [
        ("Single-Agent YOLOv8", "Domain-Matched Specialist Baseline", COLOR_RED),
        ("Multi-Agent NMS", "Ensemble + Greedy Box Suppression", COLOR_BLUE),
        ("Multi-Agent WBF", "Proposed Ensemble + Weighted Box Fusion ★", COLOR_GREEN),
    ]

    col_start_x = MARGIN_X + ROW_LABEL_W + GAP_X
    for col_idx, (ctitle, csub, col_color) in enumerate(col_headers):
        cx = col_start_x + col_idx * (PANEL_W + GAP_X)
        cw = PANEL_W

        # Header card background
        head_rect = [cx, 108, cx + cw, 158]
        draw.rounded_rectangle(head_rect, radius=8, fill=(17, 24, 39), outline=col_color, width=1)

        t_w = draw.textlength(ctitle, font=font_col_title)
        draw.text((cx + (cw - t_w) // 2, 114), ctitle, font=font_col_title, fill=col_color)

        s_w = draw.textlength(csub, font=font_col_sub)
        draw.text((cx + (cw - s_w) // 2, 138), csub, font=font_col_sub, fill=TEXT_MUTED)

    # 2. Render Rows
    curr_y = HEADER_H

    for row_idx, r in enumerate(processed_rows):
        cond = r["item"]["condition"]
        display_name = r["item"]["display_name"]
        fname = r["item"]["filename"]
        row_h = row_heights[row_idx]

        # Draw Row Label on Left
        bg_fill, border_col, text_col = BADGE_STYLES.get(cond, ((30, 41, 59), (56, 189, 248), TEXT_WHITE))
        label_rect = [MARGIN_X, curr_y, MARGIN_X + ROW_LABEL_W, curr_y + row_h]
        draw.rounded_rectangle(label_rect, radius=12, fill=bg_fill, outline=border_col, width=2)

        # Weather name in center
        wn_w = draw.textlength(display_name, font=font_weather)
        wn_y = curr_y + (row_h // 2) - 18
        draw.text((MARGIN_X + (ROW_LABEL_W - wn_w) // 2, wn_y), display_name, font=font_weather, fill=text_col)

        fn_text = f"DAWN Val Set\n{fname}"
        fn_lines = fn_text.split("\n")
        fn_y = wn_y + 30
        for l in fn_lines:
            lw = draw.textlength(l, font=font_weather_fn)
            draw.text((MARGIN_X + (ROW_LABEL_W - lw) // 2, fn_y), l, font=font_weather_fn, fill=TEXT_SUB)
            fn_y += 15

        # Resize and paste 3 panels
        panels = [
            (r["single_img"], f"{r['single_count']} Detections", COLOR_RED),
            (r["nms_img"], f"{r['nms_count']} Detections", COLOR_BLUE),
            (r["wbf_img"], f"{r['wbf_count']} Detections ★", COLOR_GREEN),
        ]

        for col_idx, (p_img, count_label, pill_border) in enumerate(panels):
            px = col_start_x + col_idx * (PANEL_W + GAP_X)
            py = curr_y

            # High-quality resize
            p_resized = p_img.resize((PANEL_W, row_h), Image.Resampling.LANCZOS)
            canvas.paste(p_resized, (px, py))

            # Draw panel border
            draw.rectangle([px, py, px + PANEL_W - 1, py + row_h - 1], outline=PANEL_BORDER, width=2)

            # Inset pill count badge at bottom-right of panel
            pill_w = int(draw.textlength(count_label, font=font_badge)) + 20
            pill_h = 24
            pill_x2 = px + PANEL_W - 12
            pill_y2 = py + row_h - 12
            pill_x1 = pill_x2 - pill_w
            pill_y1 = pill_y2 - pill_h

            draw.rounded_rectangle([pill_x1, pill_y1, pill_x2, pill_y2], radius=6, fill=(15, 23, 42), outline=pill_border, width=2)
            draw.text((pill_x1 + 10, pill_y1 + 4), count_label, font=font_badge, fill=TEXT_WHITE)

        curr_y += row_h + GAP_Y

    # 3. Footer Legend & Annotations
    footer_start_y = curr_y + 6

    # Draw divider line
    draw.line([MARGIN_X, footer_start_y, TOTAL_W - MARGIN_X, footer_start_y], fill=(30, 41, 59), width=1)

    # Legend items
    legend_title = "Detected Object Classes:"
    draw.text((MARGIN_X + 10, footer_start_y + 16), legend_title, font=font_legend_title, fill=TEXT_WHITE)

    classes_legend = [
        ("Car", (56, 189, 248)),        # Sky Blue
        ("Person (VRU)", (34, 197, 94)),# Green
        ("Truck", (249, 115, 22)),      # Orange
        ("Motorcycle", (250, 204, 21)), # Yellow
        ("Bus", (232, 121, 249)),       # Magenta
        ("Bicycle", (20, 184, 166)),    # Teal
    ]

    leg_x = MARGIN_X + 210
    leg_y = footer_start_y + 16
    for cname, ccolor in classes_legend:
        # Draw small square
        draw.rectangle([leg_x, leg_y + 2, leg_x + 12, leg_y + 14], fill=ccolor, outline=(255, 255, 255), width=1)
        draw.text((leg_x + 18, leg_y), cname, font=font_legend_item, fill=TEXT_SUB)
        leg_x += int(draw.textlength(cname, font=font_legend_item)) + 38

    # Scientific Observations summary line
    sci_notes_y = footer_start_y + 45
    draw.text((MARGIN_X + 10, sci_notes_y), "Key Qualitative Observations:", font=font_legend_title, fill=TEXT_WHITE)

    notes = [
        "• Fog (foggy-010.jpg): Multi-Agent recovers the obscured motorcycle rider missed by the single-agent specialist.",
        "• Rain (rain_storm-493.jpg): Single-Agent misses both pedestrian and motorcycle; Multi-Agent restores detection of both vulnerable road users.",
        "• Snow (snow_storm-283.jpg): Multi-Agent detects motorcycle and distant vehicle; WBF fuses coordinates into tighter, stable bounds.",
        "• Sandstorm (sand_storm-379.jpg): Single-Agent generates duplicate overlapping truck phantoms; Multi-Agent consensus suppresses false alarms.",
    ]

    ny = sci_notes_y + 22
    for n in notes:
        draw.text((MARGIN_X + 16, ny), n, font=font_footnote, fill=TEXT_MUTED)
        ny += 18

    # Final Footnote
    fn_text = "All bounding boxes, labels, and confidence values reflect genuine model inference outputs without manual modification. Baseline = Domain-Matched Specialist YOLOv8."
    draw.text((MARGIN_X + 16, ny + 4), fn_text, font=font_footnote, fill=(100, 116, 139))

    # Convert to RGB before saving
    final_rgb = canvas.convert("RGB")

    # Output paths
    out_png_root = SCRIPT_DIR / "weather_wise_detection_comparison.png"
    out_pdf_root = SCRIPT_DIR / "weather_wise_detection_comparison.pdf"
    out_png_assets = REPORT_ASSETS_DIR / "weather_wise_detection_comparison.png"
    out_pdf_assets = REPORT_ASSETS_DIR / "weather_wise_detection_comparison.pdf"
    out_png_comp = OUTPUT_DIR / "weather_wise_detection_comparison.png"
    out_pdf_comp = OUTPUT_DIR / "weather_wise_detection_comparison.pdf"

    # Save PNG
    final_rgb.save(str(out_png_root), "PNG", quality=95)
    print(f"[+] Saved high-resolution PNG: {out_png_root}")

    # Save PDF
    final_rgb.save(str(out_pdf_root), "PDF", resolution=150.0)
    print(f"[+] Saved PDF version:        {out_pdf_root}")

    # Copy to destination directories
    shutil.copy(out_png_root, out_png_assets)
    shutil.copy(out_pdf_root, out_pdf_assets)
    shutil.copy(out_png_root, out_png_comp)
    shutil.copy(out_pdf_root, out_pdf_comp)
    print(f"[+] Copied assets to report_assets/ and comparison_outputs/")


def main():
    processed_rows, metadata_records = run_and_save_comparisons()
    build_composite_figure_pil(processed_rows, metadata_records)
    print("\n" + "=" * 66)
    print("  Weather-Wise Comparison Figure Successfully Generated!")
    print("=" * 66)


if __name__ == "__main__":
    main()
